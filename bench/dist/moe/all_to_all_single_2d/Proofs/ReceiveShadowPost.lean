import bench.dist.moe.all_to_all_single_2d.Proofs.ReceiveShadowValue

/-! #1472. All completed schedules of the distributed receiver launch have
the required output. The construction of one run rules out vacuity. -/

namespace VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
open VeriTile.Dist VeriTile.Triton Layout SingleCall
open HostBarrier (midBook midMarker)
open VeriTile.Dist.HostBarrier (agentEvents)
open private chain from bench.dist.moe.all_to_all_single_2d.Proofs.GridSendDrain

variable {p : Params} {rows cols sms : Nat} {w : CellWrites} {d s : Fin p.W}
variable {init : DistState} {cs : Schedule} {f g : Config PC}

theorem output {m : DistState} (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < sms)
    (safe : ∀ d s, Shape p d s rows cols) (fresh : FreshMidMarkers p.W (Staging.ready p m))
    (run : Run (plug p rows cols (Grid.launch p sms w))
      ((plug p rows cols (Grid.launch p sms w)).initial (Staging.ready p m)) cs f) (done : Complete f) :
    Output p m f.mem := by
  have source (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :
      (Staging.ready p m).cell (sendAddr s ((p.sendOffset s d + i) * p.H + j.val)) =
        m.cell (regAddr s "input_tensor" ((p.sendOffset s d + i) * p.H + j.val)) := by
    apply Staging.staged p _ m s (List.mem_finRange s)
    apply lt_of_lt_of_le _ (Nat.mul_le_mul_right _
      (show p.sendOffset s d + i + 1 ≤ p.totalSend s by
        have := p.sendOffset_add_le_totalSend s d
        omega))
    rw [Nat.succ_mul]
    omega
  have copied (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :=
    (worker_value (s := s) (d := d) cap width pos safe fresh run (done.1 _) i hi j).trans
      (congrArg CopyGrid.copied (source s d i hi j))
  have mark (d : Fin p.W) : (midBook d).release ∈ agentEvents (midProxyOf d) f.history := by
    rw [completed safe run done]
    simp [Grid.eventsOf]
  have slot (s d : Fin p.W) (i : Nat) (hi : i < p.count s d) (j : Fin p.H) :=
    (released cap width pos safe run d (mark d) s d i hi j).trans (source s d i hi j)
  refine ⟨?_,?_,copied,slot,?_⟩
  · intro s d i hi j
    exact (congrArg (fun x : MemCell => (x.readAs .bf16).join.getD 0)
      (copied s d i hi j)).trans (CopyGrid.copied_read _)
  · intro s d i hi j
    exact congrArg (fun x : MemCell => (x.readAs .bf16).join.getD 0) (slot s d i hi j)
  · intro d off end_le
    have outside (r s : Fin p.W) : outAddr d off ∉ writes p r s := by
      rintro ⟨i,j,hi,hj,eq⟩
      have dr : d = r := by simpa [outAddr, Fin.ext_iff] using congrArg Addr.space eq
      subst r
      exact compact_outside hi hj end_le (congrArg Addr.offset eq)
    rw [frame run safe _ rfl outside]
    apply Staging.frame
    rintro r _ ⟨k,_,eq⟩
    have := congrArg Addr.region eq
    simp [outAddr,sendAddr] at this

/-- The output statement quantifies over every completed run, with no
schedule or shuffle hypothesis. The conclusion establishes partial correctness and the existence
of a complete run. Progress and race freedom remain separate obligations. -/
theorem compiled (p : Params) (sms rows cols : Nat) (active : 0 < sms)
    (small : p.W ≤ 2^31) (fit : ∀ s, p.totalSend s < 2^31)
    (cap : p.FitsCapacity) (width : 0 < p.H) (pos : 0 < rows) (wide : p.H ≤ cols)
    (limit : (p.W*p.M + rows - 1) * p.H < 2^31)
    (w : CellWrites) (m : DistState) (fresh : FreshMidMarkers p.W m) :
    let l := plug p rows cols (Sender.launch p sms w (Sender.ready_all p sms small fit))
    SoundLaunch l ∧ (∃ cs f, Run l (l.initial (Staging.ready p m)) cs f ∧ Complete f) ∧
      ∀ cs f, Run l (l.initial (Staging.ready p m)) cs f → Complete f → Output p m f.mem := by
  let tasks : Finset (Fin p.W × Fin p.W) := Finset.univ
  obtain ⟨sound,pre,post,g,run,done,_⟩ := execute p sms rows cols active small fit cap width pos
    wide limit w m fresh tasks.toList tasks.nodup_toList (by simp [tasks])
  refine ⟨sound,⟨_,g,run,done⟩,?_⟩
  intro cs f reached complete
  rw [Sender.launch_all p sms w active small fit] at reached
  have hf : FreshMidMarkers p.W (Staging.ready p m) := by
    intro r
    unfold Staging.ready
    rw [Staging.frame]
    · exact fresh r
    · rintro i _ ⟨k, _, he⟩
      have := congrArg Addr.region he
      simp [midMarker, sendAddr] at this
  exact output cap width active (shapes pos width wide small cap limit) hf reached complete


#axiomsClean output
/--
info: Trust assumptions used by output:
  none
-/
#guard_msgs in
#print_trust_assumptions output

#axiomsClean compiled
/--
info: Trust assumptions used by compiled:
  none
-/
#guard_msgs in
#print_trust_assumptions compiled

end VeriTile.Bench.MoeAllToAllSingle2D.Receive.Distributed.Shadow
