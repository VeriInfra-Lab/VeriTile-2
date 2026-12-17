import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveAllowed

/-! D1 #1472. A worker may wait on its rank's mid marker or execute
the compiled copy. Neither step changes the state observed by the
projected grid outside the output region. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist Layout SingleCall

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
  {init : DistState} {cs : Schedule} {f g : Config PC}

/-- Project away one receiver choice. The change in history is tracked
explicitly even when the worker only runs an idle segment. -/
theorem work {u : Config PC}
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (rel : Rel p.W f g) (safe : ∀ d s, Shape p d s rows cols)
    (st : step (plug p rows cols (Grid.launch p sms w)) f (.agent (worker d s)) u) :
    Rel p.W u g := by
  have untouched (a : Agent) (ha : control p.W a = true) : a ≠ worker d s := by
    rintro rfl
    simp [control,role_worker] at ha
  cases st with
  | @segment _ q seg mem pc code _ _ ok =>
    refine ⟨?_,rel.pending,rel.log.work d s _ _,fun a ha =>
      (Function.update_of_ne (untouched a ha) _ _).trans (rel.pc _ ha)⟩
    rw [code,program_worker] at ok
    cases q with
    | copyAll =>
      intro addr off
      have frame : mem.cell addr = f.mem.cell addr := by
        apply (segment_sound (safe d s)).frame _ _ ok
        rintro ⟨i,j,hi,hj,rfl⟩
        exact off rfl
      exact frame.trans (rel.same _ off)
    | _ => cases ok; exact rel.same
  | @fire _ h tail k final values pc _ group =>
    obtain ⟨q,m,emit⟩ := emitted run pc
    rw [program_worker] at emit
    cases q <;> cases emit
    cases group with
    | cons _ _ _ fired rest =>
      cases rest
      cases fired
      exact ⟨rel.same,rel.pending,rel.log.wait d s,fun a ha =>
        (Function.update_of_ne (untouched a ha) _ _).trans (rel.pc _ ha)⟩

#axiomsClean work
/--
info: Trust assumptions used by work:
  none
-/
#guard_msgs in
#print_trust_assumptions work

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
