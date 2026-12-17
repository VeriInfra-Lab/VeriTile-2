import bench.dist.moe.all_to_all_single_2d.Proofs.MixedSync

/-! #1472. The compiled CTA is total on its supported domain. Lifting
the copy for progress needs only the marker frame, not equal payloads. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
  {f g z : Config PC}

private theorem marker_after_worker {m n : DistState} (safe : Shape p d s rows cols)
    (ran : (segment p rows cols d s).run m = some n) : Marked n m := by
  intro q region
  apply (segment_sound safe).frame m n ran q
  rintro ⟨i,j,_,_,rfl⟩
  simp [outAddr] at region

/-- Retire the corresponding receiver in the mixed launch. The two
runs can have different data, but the worker writes only output. -/
theorem lift_worker (safe : ∀ d s, Shape p d s rows cols)
    (syn : Sync p.W f g)
    (pc : g.pc (worker d s) = some (.ready .copyAll))
    (st : step (plug p rows cols (Grid.launch p sms w)) g (.agent (worker d s)) z) :
    ∃ u, step (Combined.launch p rows cols (Grid.launch p sms w)) f (.agent (worker d s)) u ∧
      Sync p.W u z := by
  cases st with
  | fire wait => rw [pc] at wait; cases wait
  | @segment _ cur seg mem ready code _ access success =>
    obtain rfl := Cursor.ready.inj (Option.some.inj (ready.symm.trans pc))
    have prog : (Combined.launch p rows cols (Grid.launch p sms w)).program (worker d s) =
        program p rows cols d s := by simp [Combined.launch,decode_worker]
    rw [program_worker] at code
    change seg = segment p rows cols d s at code
    subst seg
    obtain ⟨other,ran,_⟩ := segment_result (safe d s) f.mem
    refine ⟨_,step.segment (seg := segment p rows cols d s) (pc := .copyAll)
      (by rw [syn.pc]; exact pc) (by rw [prog]; rfl) rfl ?_ ran,
      ?_,syn.pending,syn.log.keep _,?_⟩
    · intro q hit
      obtain ⟨acc,free⟩ := access q hit
      exact ⟨acc,fun flight => free ((Log.flight (x := f.toMachine) (y := g.toMachine)
        syn.log q).mp flight)⟩
    · intro q region
      have leftEq := marker_after_worker (safe d s) ran q region
      have rightEq := marker_after_worker (safe d s) success q region
      exact leftEq.trans ((syn.same q region).trans rightEq.symm)
    · simp only [syn.pc,prog,program_worker,program]

#axiomsClean marker_after_worker
/--
info: Trust assumptions used by marker_after_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions marker_after_worker

#axiomsClean lift_worker
/--
info: Trust assumptions used by lift_worker:
  none
-/
#guard_msgs in
#print_trust_assumptions lift_worker

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
