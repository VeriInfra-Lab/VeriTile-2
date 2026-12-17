import bench.dist.moe.all_to_all_single_2d.Proofs.MixedWorker
import bench.dist.moe.all_to_all_single_2d.Proofs.MixedFire

/-! #1472. At equal cursors the ordinary segments either do
nothing in both memories or copy the same receive tile. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist VeriTile.Triton Layout SingleCall StagedPrefix
open HostBarrier (midBook midMarker)
open Staging (book)
open Shadow (packet)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

open private original idle from bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveProjection

variable {a : Agent} {u : Config PC}

private theorem idle_or_copy (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    {pc : PC} (atPC : g.pc a = some (.ready pc)) (m : DistState) :
    let pr := (plug p rows cols (Grid.launch p sms w)).program a
    (pr.segment pc = idleSeg a ∧ pr.next pc m = pr.next pc g.mem) ∨
      ∃ d s : Fin p.W, a = worker d s ∧ pc = .copyAll := by
  rcases Shadow.active reach atPC with ctrl | ⟨d,s,rfl⟩
  · left
    rw [(original ctrl).1]
    exact idle ctrl pc m g.mem
  · dsimp only
    rw [program_worker]
    by_cases same : pc = .copyAll
    · exact .inr ⟨d,s,rfl,same⟩
    · cases pc <;> first | exact .inl ⟨rfl,rfl⟩ | contradiction

theorem ordinary (safe : ∀ d s, Shape p d s rows cols)
    (reach : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p init)) cs g)
    (rel : Rel p (Grid.launch p sms w) f g)
    (nc : ∀ r : Fin p.W, a ≠ copyAgentOf r)
    (eq : f.pc a = g.pc a)
    (ready : ∀ s pid : Fin p.W, a = sendAgentOf s pid → f.pc a ≠ none → Ready p s f.mem g.mem)
    (st : step (Combined.launch p rows cols (Grid.launch p sms w)) f (.agent a) u) :
    ∃ z, step (plug p rows cols (Grid.launch p sms w)) g (.agent a) z ∧
      Rel p (Grid.launch p sms w) u z := by
  cases st with
  | fire pc own evs => exact fire safe reach rel nc eq ready pc own evs
  | @segment _ pc seg mem atPC code own access ok =>
    have other := eq.symm.trans atPC
    rcases idle_or_copy reach other f.mem with ⟨id,next⟩ | ⟨d,s,rfl,rfl⟩
    · obtain ⟨segEq,nextEq⟩ := Combined.same_program safe reach other
      rw [segEq,id] at code
      subst seg
      have data : f.mem = mem := Option.some.inj ok
      subst mem
      refine ⟨_,step.segment (seg := idleSeg a) (mem := g.mem) other id.symm rfl
        (fun _ h => by simp [idleSeg] at h) rfl,rel.same,rel.source,rel.pending,rel.live,
        rel.log.keep _,?_⟩
      intro b
      by_cases same : b = a
      · subst b
        refine .inl ⟨nc,?_,fun s i e _ => ready s i e (by rw [atPC]; simp)⟩
        simp only [Function.update_self,nextEq,next]
      · simpa only [Function.update_of_ne same] using rel.pc b
    · exact worker_data safe rel atPC other (.segment atPC code own access ok)


#axiomsClean idle_or_copy
/--
info: Trust assumptions used by idle_or_copy:
  none
-/
#guard_msgs in
#print_trust_assumptions idle_or_copy

#axiomsClean ordinary
/--
info: Trust assumptions used by ordinary:
  none
-/
#guard_msgs in
#print_trust_assumptions ordinary

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
