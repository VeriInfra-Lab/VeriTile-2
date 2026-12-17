import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProjection

/-! D1 #1472. A receive worker can reach the compiled copy only through
its own successful mid-marker wait. Keep the reachable pre-fire state
so a separate argument can project that precise prefix. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midMarker)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

/-- No shape or freshness assumption is needed to invert the worker's
control flow. The marker is read from the state before the wait fires. -/
theorem worker_ready
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    (d s : Fin p.W) {q : PC} (pc : f.pc (worker d s) = some (.ready q)) :
    q = .copyAcquire ∨ (q = .copyAll ∧ ∃ ys z us,
      Run (plug p rows cols (Grid.launch p sms w))
        ((plug p rows cols (Grid.launch p sms w)).initial init) ys z ∧
      Run (plug p rows cols (Grid.launch p sms w)) z us f ∧
      ∃ n, (z.mem.cell (midMarker d)).readAs .nat = some n ∧ 1 ≤ n) := by
  let l := plug p rows cols (Grid.launch p sms w)
  let reached := q = .copyAcquire ∨ (q = .copyAll ∧ ∃ ys z us,
    Run l (l.initial init) ys z ∧ Run l z us f ∧
    ∃ n, (z.mem.cell (midMarker d)).readAs .nat = some n ∧ 1 ≤ n)
  have go {x y : Config PC} {xs} (path : Run l x xs y) :
      ∀ {pre post}, Run l (l.initial init) pre x → Run l y post f →
        (x.pc (worker d s) = some (.ready q) → reached) →
        y.pc (worker d s) = some (.ready q) → reached := by
    induction path with
    | nil => exact fun _ _ h => h
    | @cons x u y c xs st rest ih =>
      intro pre post before after prev
      apply ih (chain before (.cons st (.nil _))) after
      intro ready
      have suffix := chain (.cons st rest) after
      cases st with
      | @segment a i _ _ _ _ _ _ _ =>
        dsimp only at ready
        by_cases eq : worker d s = a
        · rw [← eq,Function.update_self,program_worker] at ready
          cases i <;> cases ready
        · exact prev (by rwa [Function.update_of_ne eq] at ready)
      | @fire a h t k final values wait _ events =>
        dsimp only at ready
        by_cases eq : worker d s = a
        · subst a
          obtain ⟨i,m,emit⟩ := emitted before wait
          rw [program_worker] at emit
          cases i <;> cases emit
          rw [Function.update_self] at ready
          cases ready
          cases events with
          | cons _ _ _ fired _ =>
            cases fired with
            | wait _ _ _ _ _ old read enabled =>
              exact .inr ⟨rfl,pre,x,_,before,suffix,old,read,enabled⟩
        · exact prev (by rwa [Function.update_of_ne eq] at ready)
      | deliver => exact prev ready
  refine go run (.nil _) (.nil _) ?_ pc
  intro start
  simp only [Launch.initial,start_worker,Option.map_some] at start
  cases start
  exact .inl rfl

#axiomsClean worker_ready
/--
info: Trust assumptions used by worker_ready:
  none
-/
#guard_msgs in
#print_trust_assumptions worker_ready

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
