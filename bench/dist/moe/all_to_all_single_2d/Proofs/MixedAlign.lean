import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFinishCopy
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFinishSender
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedClear

/-! #1472. Retire only outstanding copies and pass only outstanding
sender acquires. None of these steps needs a delivery or a worker. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

private theorem sweep {I : Type} {l : Launch PC} {pred : Config PC → Prop}
    (agent : I → Agent) (goal : Agent → Option (Cursor PC)) (xs : List I)
    (inv : pred f) (one : ∀ i z, pred z → ∃ ys u, Run l z ys u ∧ pred u ∧
      u.pc (agent i) = goal (agent i) ∧ (∀ b, b ≠ agent i → u.pc b = z.pc b)) :
    ∃ ys u, Run l f ys u ∧ pred u ∧
      (∀ i ∈ xs, u.pc (agent i) = goal (agent i)) ∧
      (∀ b, (∀ i ∈ xs, b ≠ agent i) → u.pc b = f.pc b) := by
  induction xs generalizing f with
  | nil => exact ⟨[],f,.nil _,inv,by simp,fun _ _ => rfl⟩
  | cons a xs ih =>
    obtain ⟨xs',v,run,next,ok,keep⟩ := one a f inv
    obtain ⟨ys,u,tail,last,all,frame⟩ := ih next
    refine ⟨_,u,chain run tail,last,?_,fun b ne => ?_⟩
    · intro i hi
      rcases List.mem_cons.mp hi with rfl | mem
      · by_cases seen : ∃ j ∈ xs, agent i = agent j
        · obtain ⟨j,hj,e⟩ := seen
          rw [e]
          exact all j hj
        · exact (frame _ (by simpa using seen)).trans ok
      · exact all i mem
    · exact (frame b (fun i hi => ne i (List.mem_cons_of_mem _ hi))).trans
        (keep b (ne _ List.mem_cons_self))

theorem align (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g) :
    ∃ ys u, Run (Combined.launch p rows cols (Grid.launch p sms w)) f ys u ∧
      Sync p.W u g := by
  let l := Combined.launch p rows cols (Grid.launch p sms w)
  let R := fun z => Rel p (Grid.launch p sms w) z g
  let off := fun z : Config PC => ∀ r : Fin p.W, z.pc (copyAgentOf r) = none
  let ranks := List.finRange p.W
  obtain ⟨xs,v,run,next,done,_⟩ := sweep (l := l) (pred := R) copyAgentOf g.pc ranks rel
    (fun r z hz => by
      obtain ⟨ys,u,mv,nxt,ok,frame⟩ := finish_copy safe reach hz r
      exact ⟨ys,u,mv,nxt,ok.trans (copy_position r hz).1.symm,frame⟩)
  have retired : off v := fun r => (done r (by simp [ranks])).trans (copy_position r next).1
  let send := fun i : Fin p.W × Fin p.W => sendAgentOf i.1 i.2
  obtain ⟨ys,u,tail,⟨endRel,endOff⟩,all,_⟩ := sweep (l := l) (pred := fun z => R z ∧ off z)
    send g.pc (ranks.product ranks) ⟨next,retired⟩ (fun i z hz => by
      obtain ⟨zs,t,mv,nxt,ok,frame⟩ := finish_sender (rows := rows) (cols := cols)
        hz.1 hz.2 i.1 i.2 (clear safe reach hz.1 _ (by simp [book]))
      refine ⟨zs,t,mv,⟨nxt,fun r => ?_⟩,ok,frame⟩
      exact (frame _ (Ne.symm (HostBarrier.sendAgent_ne_copyAgent _ _ _))).trans (hz.2 r))
  refine ⟨_,u,chain run tail,Sync.of_rel endRel ?_⟩
  funext a
  rcases endRel.pc a with ⟨_,eq,_⟩ | ⟨r,i,_,rfl,_⟩ | ⟨r,rfl,noneAt,_⟩
  · exact eq
  · exact all (r,i) (by simp [ranks])
  · exact (endOff r).trans noneAt.symm


#axiomsClean sweep
/--
info: Trust assumptions used by sweep:
  none
-/
#guard_msgs in
#print_trust_assumptions sweep

#axiomsClean align
/--
info: Trust assumptions used by align:
  none
-/
#guard_msgs in
#print_trust_assumptions align

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
