import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveAdds

/-! D1 #1472. Order a delivery before a concrete receiving CTA via its
rank's mid-barrier proxy. The physical sender PID may own several puts. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)

variable {p : Params} {rows cols sms : Nat} {w : CellWrites}
  {init : DistState} {cs : Schedule} {f : Config PC}

/-- The D1:184 completion and a D1:188–203 receive worker on the
same rank and stream. The second issuer is the individual worker. -/
def midUse {W : Nat} (d s : Fin W) : CurrentStreamOrder.Use :=
  ⟨⟨d,0⟩, ⟨HostBarrier.midProxy d, "all_to_all_single_2d_fixed.py:184", 0⟩,
    ⟨worker d s, "all_to_all_single_2d_fixed.py:188-203", 0⟩, 2, .queued ⟨d,0⟩ 3⟩

/-- The six observed occurrences give a counting edge from delivery
to the issuer's threshold wait and an HB chain to the copy. Worker t
can differ from the delivering source s. The B3(b) order is a premise. -/
theorem delivery_worker_hb (safe : ∀ d s, Shape p d s rows cols)
    (fresh : FreshMidMarkers p.W init)
    (order : ∀ d s : Fin p.W, Assumption.same_rank_current_stream_order (midUse d s))
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial init) cs f)
    {s d pid t : Fin p.W} {i iw irv irel iacq icopy start : Nat} {q : Addr}
    (space : q.space = .global d.val) (lt : i < iw) (wlt : iw < irv) (rlt : irv < irel)
    (relLt : irel < iacq) (acqLt : iacq < icopy)
    (delivery : f.history[i]? = some (.delivered (sendAgentOf s pid) (Grid.transfer p s pid d) start))
    (wait : f.history[iw]? = some (.issued (midProxyOf d) ⟨midProxyOf d,
      .wait (.delivered (sendAgentOf s pid)) .ge (Grid.targets p.W sms pid).length
        (.shmem .acquire), .noValue⟩))
    (rv : f.history[irv]? = some (.issued (midProxyOf d)
      ⟨midProxyOf d, .wait midCounter .ge p.W (.shmem .acquire), .noValue⟩))
    (release : f.history[irel]? = some (.issued (midProxyOf d)
      ⟨midProxyOf d, (midBook d).release, .noValue⟩))
    (acquire : f.history[iacq]? = some (.issued (worker d t)
      ⟨worker d t, (midBook d).acquire, .noValue⟩))
    (copy : f.history[icopy]? = some (.segment (worker d t) (reads p d t) (writes p d t))) :
    CountingEdge (plug p rows cols (Grid.launch p sms w)) f.history q i iw ∧
    HB (plug p rows cols (Grid.launch p sms w)) f.history q i icopy := by
  let l := plug p rows cols (Grid.launch p sms w)
  have counted : CountingEdge l f.history q i iw := by
    refine ⟨sendAgentOf s pid, .complete (Grid.transfer p s pid d), midProxyOf d,
      .delivered (sendAgentOf s pid), 1, .shmem .release, .ge, (Grid.targets p.W sms pid).length,
      .shmem .acquire, lt, ?_, rfl, ?_, Or.inl rfl, ?_, ?_, ⟨rfl,rfl,Or.inr space⟩⟩
    · rw [delivery]; rfl
    · rw [wait]; rfl
    · intro h; exact h
    · intro k x _ _ hit
      exact delivery_only_adds safe run _ x (List.mem_of_getElem? hit)
  have proxy : HB l f.history q iw irv :=
    .single ⟨_,_,wait,rv,wlt,Or.inl ⟨midProxyOf d,rfl,rfl⟩⟩
  let guarded : CurrentStreamOrder.GuardedHistory l (midUse d t) (midBook d)
      ((midBook d).plan (midUse d t)) f iacq :=
    { source := .pinned (order d t)
        ⟨rfl, by simp [midBook,midMarker], by simp [midBook], by simp [midBook], by
          intro a ha; simp [midBook] at ha; subst ha; rfl⟩
      initial := init
      schedule := cs
      run := run
      initialZero := fresh d
      completionAt := fun _ => irv
      releaseAt := fun _ => irel
      beforeRelease := fun _ _ => rlt
      atCompletion := fun entry he => by
        simp [CurrentStreamOrder.Bookkeeping.plan,midBook] at he
        obtain ⟨rfl,_⟩ := he
        exact ⟨_,rv,rfl⟩
      beforeWait := fun _ _ => relLt
      atRelease := fun entry he => by
        simp [CurrentStreamOrder.Bookkeeping.plan,midBook] at he
        obtain ⟨rfl,rfl⟩ := he
        exact release
      atWait := acquire }
  have handoff : HB l f.history q irv iacq :=
    CurrentStreamOrder.sourceCompletion (midUse d t) (midBook d) _ guarded
      (fun x hx => marker_adds safe run d x (List.mem_of_mem_take hx))
      q (midProxyOf d) (List.mem_singleton_self _)
  have localCopy : HB l f.history q iacq icopy :=
    .single ⟨_,_,acquire,copy,acqLt,Or.inl ⟨worker d t,rfl,rfl⟩⟩
  exact ⟨counted,((counted.hb.trans proxy).trans handoff).trans localCopy⟩

#axiomsClean delivery_worker_hb
/--
info: Trust assumptions used by delivery_worker_hb:
  same_rank_current_stream_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions delivery_worker_hb

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
