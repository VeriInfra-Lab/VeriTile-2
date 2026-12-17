import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFrame

/-! D1 #1472. The compiled receive CTA sees the same slotted input
in the mixed and pre-staged launches. Neither input staging nor the
sender markers overlap its compact writes. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
  {f g u : Config PC}

private theorem stable_worker {m n : DistState} (safe : Shape p d s rows cols)
    (ran : (segment p rows cols d s).run m = some n) : Stable n m := by
  intro q region
  apply (segment_sound safe).frame m n ran q
  rintro ⟨i,j,_,_,rfl⟩
  simp [outAddr] at region

/-- Each written cell is the same conversion of the same input.
Both executions preserve the other cells covered by Same. -/
private theorem same_worker {m n x y : DistState} (safe : Shape p d s rows cols)
    (same : Same m n)
    (left : (segment p rows cols d s).run m = some x)
    (right : (segment p rows cols d s).run n = some y) : Same x y := by
  intro q ns nm
  by_cases hit : q ∈ writes p d s
  · obtain ⟨i,j,hi,hj,rfl⟩ := hit
    obtain ⟨x',run,read⟩ := segment_result safe m
    obtain ⟨y',run',read'⟩ := segment_result safe n
    have hx : x = x' := Option.some.inj (left.symm.trans run)
    have hy : y = y' := Option.some.inj (right.symm.trans run')
    rw [hx,hy,read i j hi hj,read' i j hi hj]
    exact congrArg CopyGrid.copied
      (same _ (by simp [recvAddr]) (by simp [recvAddr]))
  · rw [(segment_sound safe).frame _ _ left q hit,
      (segment_sound safe).frame _ _ right q hit]
    exact same q ns nm

/-- A worker at its copy cursor takes the same choice in both launches,
finishing its actual compiled segment and retiring in both schedules. -/
theorem worker_data (safe : ∀ d s, Shape p d s rows cols)
    (rel : Rel p (Grid.launch p sms w) f g)
    (atPC : f.pc (worker d s) = some (.ready .copyAll))
    (otherPC : g.pc (worker d s) = some (.ready .copyAll))
    (st : step (Combined.launch p rows cols (Grid.launch p sms w)) f (.agent (worker d s)) u) :
    ∃ z, step (plug p rows cols (Grid.launch p sms w)) g (.agent (worker d s)) z ∧
      Rel p (Grid.launch p sms w) u z := by
  cases st with
  | fire wait => rw [atPC] at wait; cases wait
  | @segment _ pc seg mem ready code _ access success =>
    obtain rfl := Cursor.ready.inj (Option.some.inj (ready.symm.trans atPC))
    have prog : (Combined.launch p rows cols (Grid.launch p sms w)).program (worker d s) =
        program p rows cols d s := by simp [Combined.launch,decode_worker]
    rw [prog] at code
    change seg = segment p rows cols d s at code
    subst seg
    obtain ⟨other,ran,_⟩ := segment_result (safe d s) g.mem
    have left := stable_worker (safe d s) success
    have right := stable_worker (safe d s) ran
    refine ⟨_,step.segment (seg := segment p rows cols d s) otherPC
      (by rw [program_worker]; rfl) rfl ?_ ran,
      same_worker (safe d s) rel.same success ran,rel.source.stable left right,rel.pending,
      fun o ho r j who => (rel.live o ho r j who).stable left right,rel.log.keep _,?_⟩
    · intro q hit
      obtain ⟨acc,free⟩ := access q hit
      exact ⟨acc,fun flight => free ((Log.flight (x := f.toMachine) (y := g.toMachine)
        rel.log q).mpr flight)⟩
    · intro a
      by_cases eq : a = worker d s
      · subst a
        simp only [Function.update_self,prog,program_worker,program,Next.cursor]
        refine .inl ⟨?_,rfl,fun _ _ _ ne => (ne rfl).elim⟩
        intro r same
        have role := roleOf_copy r
        rw [← same,role_worker] at role
        contradiction
      · simp only [Function.update_of_ne eq]
        exact (rel.pc a).stable left right

#axiomsClean stable_worker
/--
info: Trust assumptions used by stable_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions stable_worker

#axiomsClean same_worker
/--
info: Trust assumptions used by same_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions same_worker

#axiomsClean worker_data
/--
info: Trust assumptions used by worker_data:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_data

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
