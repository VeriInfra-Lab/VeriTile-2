import bench.dist.moe.all_to_all_single_2d.Proofs.GridMarkerAdds
import bench.dist.moe.all_to_all_single_2d.Proofs.GridCopyCausal
import bench.dist.moe.all_to_all_single_2d.Proofs.GridMidCausal

/-! #1472. Order an actual strided-grid delivery before the copy that
can read it. As in SingleCall, use the B3(b) handoff only on the
destination rank. A shared sender uses the full delivery threshold. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Grid
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open VeriTile.Dist.HostBarrier (agentEvents)
open HostBarrier (sendAgent midCall midTeam midRound trailCall trailTeam trailRound)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain
open private stays_finished from bench.dist.moe.all_to_all_single_2d.Proofs.GridIssue

variable {p : Params} {sms : Nat} {w : CellWrites} {init : DistState} {cs : Schedule} {f : Config PC}

/-- The first edge counts every put issued by this physical PID. The
remaining edges are the same program and stream edges as in SingleCall. -/
theorem delivery_copy_order
    (hFresh : FreshMidMarkers p.W init)
    (hOrder : ∀ r : Fin p.W, Assumption.same_rank_current_stream_order (HostBarrier.midStreamUse r.val))
    (run : Run (launch p sms w) ((launch p sms w).initial init) cs f)
    {s d pid : Fin p.W} {idel icopy start : Nat} {q : Addr}
    (hqSpace : q.space = .global d.val) (target : d ∈ targets p.W sms pid) (pos : 0 < sms)
    (hqRead : (p.copyAllReads d).Nonempty)
    (hdel : f.history[idel]? = some (.delivered (sendAgent s pid) (transfer p s pid d) start))
    (hcopy : f.history[icopy]? = some (.segment (copyAgentOf d) (p.copyAllReads d)
      (p.copyAllWrites d "output"))) :
    idel < icopy ∧ HB (launch p sms w) f.history q idel icopy := by
  obtain ⟨irel, iacq, hirelLt, hiacqLt, hirel, hiacq⟩ := copy_causal run hFresh d icopy hqRead hcopy
  have active : pid.val < sms := by
    rw [← beq_iff_eq.mp (List.mem_filter.mp target).2]
    exact Nat.mod_lt _ pos
  obtain ⟨iw, irv, hiwLt, hirvLt, hiw, hirv⟩ := mid_causal run s d pid active irel hirel
  have first := delivery_lt run hdel hiw
  have h1 := (delivery_counted run s d pid idel iw start q hqSpace hdel hiw first).2.2.2.2
  refine ⟨by omega, ?_⟩
  -- Hop 2: `iw → irv` via PO on `midProxyOf d`
  have h2 : HB (launch p sms w) f.history q iw irv :=
    .single ⟨_, _, hiw, hirv, hiwLt, Or.inl ⟨midProxyOf d, rfl, rfl⟩⟩
  -- Hop 3: `irv → iacq` via allowlisted B3(b) `CurrentStreamOrder.sourceCompletion`
  let g : CurrentStreamOrder.GuardedHistory (launch p sms w) (HostBarrier.midStreamUse d.val)
      (HostBarrier.midBook d.val) ((HostBarrier.midBook d.val).plan (HostBarrier.midStreamUse d.val)) f iacq :=
    { source := HostBarrier.midMarker_plan d.val {x | x.region ≠ "D1.mid.stream"} (by simp [HostBarrier.midMarker]) (hOrder d)
      initial := init
      schedule := cs
      run := run
      initialZero := hFresh d
      completionAt := fun _ => irv
      releaseAt := fun _ => irel
      beforeRelease := fun entry hentry => by
        simp [CurrentStreamOrder.Bookkeeping.plan, HostBarrier.midBook] at hentry; exact hirvLt
      atCompletion := fun entry hentry => by
        simp [CurrentStreamOrder.Bookkeeping.plan, HostBarrier.midBook] at hentry
        obtain ⟨rfl, _⟩ := hentry
        exact ⟨_, hirv, rfl⟩
      beforeWait := fun entry hentry => by
        simp [CurrentStreamOrder.Bookkeeping.plan, HostBarrier.midBook] at hentry; exact hirelLt
      atRelease := fun entry hentry => by
        simp [CurrentStreamOrder.Bookkeeping.plan, HostBarrier.midBook] at hentry
        obtain ⟨rfl, rfl⟩ := hentry
        exact hirel
      atWait := hiacq }
  have h3 : HB (launch p sms w) f.history q irv iacq :=
    CurrentStreamOrder.sourceCompletion (HostBarrier.midStreamUse d.val) (HostBarrier.midBook d.val) _ g
      (fun x hx => marker_adds run d x (List.mem_of_mem_take hx))
      q (midProxyOf d) (List.mem_singleton_self _)
  -- Hop 4: `iacq → icopy` via PO on `copyAgentOf d`
  have h4 : HB (launch p sms w) f.history q iacq icopy :=
    .single ⟨_, _, hiacq, hcopy, hiacqLt, Or.inl ⟨copyAgentOf d, rfl, rfl⟩⟩
  exact ((h1.trans h2).trans h3).trans h4


#axiomsClean delivery_copy_order
/--
info: Trust assumptions used by delivery_copy_order:
  same_rank_current_stream_order (semantic source)
  same_rank_stream_join_order (semantic source)
-/
#guard_msgs in
#print_trust_assumptions delivery_copy_order

end VeriTile.Bench.MoeAllToAllSingle2D.Grid
