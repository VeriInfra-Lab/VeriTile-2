import bench.dist.moe.all_to_all_single_2d.Proofs.MixedHost

/-! D1 #1472. Projecting away staging and then the distributed
receivers preserves the histories needed by both host proxies. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
open VeriTile.Dist Layout SingleCall

/-- Erased nonempty segments and marker operations belong only to
staging copies and senders. An erased idle segment has empty footprints. -/
theorem preserves_mixed {W : Nat} {h k : History} (log : Log W h k) (r : Fin W) :
    Preserves (midProxyOf r) h k ∧ Preserves (trailProxyOf r) h k := by
  have go (a : Agent) (copy : ∀ d : Fin W, copyAgentOf d ≠ a)
      (send : ∀ d i : Fin W, sendAgentOf d i ≠ a) : Preserves a h k := by
    induction log with
    | nil => exact .nil
    | keep _ x ih => exact ih.keep x
    | deliver _ b t i j ih => exact ih.deliver b t i j
    | stage _ x _ extra ih =>
      cases extra with
      | work d n => exact ih.segment _ _ _ (fun eq => (copy d eq).elim)
      | idle => exact ih.segment _ _ _ (fun _ => ⟨rfl,rfl⟩)
      | release d => exact ih.issue _ _ (copy d) (copy d)
      | acquire d i => exact ih.issue _ _ (send d i) (send d i)
  exact ⟨go _ (fun _ => (HostBarrier.midProxy_ne_copyAgent _ _).symm)
      (fun _ _ => HostBarrier.sendAgent_ne_midProxy _ _ _),
    go _ (fun _ => (HostBarrier.trailProxy_ne_copyAgent _ _).symm)
      (fun _ _ => HostBarrier.sendAgent_ne_trailProxy _ _ _)⟩

/-- Neither a receiver segment nor its issued acquire can belong to
an agent admitted as a host proxy. -/
theorem preserves_shadow {W : Nat} {h k : History} (log : Shadow.Match W h k) (r : Fin W) :
    Preserves (midProxyOf r) h k ∧ Preserves (trailProxyOf r) h k := by
  have go (a : Agent) (proxy : Shadow.control W a = true) : Preserves a h k := by
    have other (d s : Fin W) : worker d s ≠ a := by
      rintro rfl
      simp [Shadow.control,role_worker] at proxy
    induction log with
    | nil => exact .nil
    | keep _ x ih => exact ih.keep x
    | deliver _ b t i j ih => exact ih.deliver b t i j
    | work _ d s rs ws ih => exact ih.segment _ _ _ (fun eq => (other d s eq).elim)
    | wait _ d s ih => exact ih.issue _ _ (other d s) (other d s)
  exact ⟨go _ (by simp [Shadow.control,roleOf_mid]),go _ (by simp [Shadow.control,roleOf_trail])⟩

#axiomsClean preserves_mixed
/--
info: Trust assumptions used by preserves_mixed:
  none
-/
#guard_msgs in
#print_trust_assumptions preserves_mixed

#axiomsClean preserves_shadow
/--
info: Trust assumptions used by preserves_shadow:
  none
-/
#guard_msgs in
#print_trust_assumptions preserves_shadow

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Combined.Mixed
