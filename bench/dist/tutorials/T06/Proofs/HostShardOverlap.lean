import bench.dist.tutorials.T06.Proofs.HostShardRanges

/-! Unsigned #2071. Duplicating the range of the first scatter worker
retains two distinct thread identities and loses race freedom. -/
namespace VeriTile.Bench.T06.HostShard.Stream.Sweep
open VeriTile.Dist VeriTile.Triton LocalReduction
noncomputable section
open Classical

/-- Change only the read and write sets of the second thread. -/
def overlap (g : Shape) : Job :=
  let job := workers g 0 1 (.scatterRound 0)
  { job with
    reads := Function.update job.reads (lane 0 1) (job.reads (lane 0 0))
    writes := Function.update job.writes (lane 0 1) (job.writes (lane 0 0)) }

private def occurrence (g : Shape) (i : Nat) : Occurrence :=
  .segment (lane 0 i) ((overlap g).reads (lane 0 i)) ((overlap g).writes (lane 0 i))

private theorem apart (g : Shape) (p : Addr) :
    ¬ HB (overlap g).launch [occurrence g 0, occurrence g 1] p 0 1 := by
  intro hb
  cases hb with
  | tail first edge => exact absurd (HB.lt first) (by have := HB.lt (.single edge); omega)
  | single edge =>
    obtain ⟨x,y,hx,hy,_,why⟩ := edge
    obtain rfl : x = occurrence g 0 := (Option.some.inj hx).symm
    obtain rfl : y = occurrence g 1 := (Option.some.inj hy).symm
    rcases why with po | round | delivery | sync | count | barrier | quiet
    · obtain ⟨a,h₀,h₁⟩ := po
      have eq : lane 0 0 = lane 0 1 := (Option.some.inj h₀).trans (Option.some.inj h₁).symm
      cases eq
    · obtain ⟨_,_,_,_,_,_,_,_,bad,_⟩ := round
      cases bad
    · obtain ⟨_,_,bad,_⟩ := delivery
      cases bad
    · obtain ⟨_,_,_,_,bad,_⟩ := sync
      cases bad
    · obtain ⟨_,_,_,_,_,_,_,_,_,_,bad,_⟩ := count
      cases bad
    · obtain ⟨_,_,_,_,_,_,bad,_⟩ := barrier
      cases bad
    · obtain ⟨_,_,_,bad⟩ := quiet.delivered
      cases bad

/-- Both physical threads can execute. Their two plain stores to the
first contribution race even though both compute the same value. -/
theorem overlapping_scatter (g : Shape) (ne : 0 < g.size) (m : DistState) :
    ¬ DRF (overlap g).launch m := by
  let j := workers g 0 1 (.scatterRound 0)
  let i : Contribution g.size := (0,0,⟨0,ne⟩)
  let p := scatter 0 i
  have diff : lane 0 0 ≠ lane 0 1 := by simp [lane]
  have wrote : p ∈ j.writes (lane 0 0) := by
    refine ⟨⟨i,?_,rfl⟩,?_⟩
    · change rankAt (node 0) 0 = 0
      decide
    · obtain ⟨_,h₁,h₂⟩ := assigned g 0 1 i 0
      rw [show p = scatter 0 i from rfl,h₁,h₂]
      simp [worker,own,ShardReaders.slot,i]
  have access (a : Agent) (q : Addr) (hit : q ∈ j.reads (lane 0 0) ∪ j.writes (lane 0 0)) :
      AccessibleAt (overlap g).launch.symm a q := by
    rcases hit with ⟨⟨u,_,rfl⟩,_⟩ | ⟨⟨u,_,rfl⟩,_⟩ <;>
      exact ⟨accessible_global _ _, .inr rfl⟩
  intro drf
  apply drf [.agent (lane 0 0),.agent (lane 0 1)] _
    (.cons (.segment (pc := ()) (by
        simp [Job.launch,Launch.initial,overlap,workers]
        exact ⟨0,by decide,rfl⟩) rfl rfl ?_ rfl)
      (.cons (.segment (pc := ()) ?_ rfl rfl ?_ rfl) (.nil _)))
  · refine ⟨0,1,occurrence g 0,occurrence g 1,p,.store,.store,.plain,.plain,
      by decide,rfl,rfl,?_,?_,.inl rfl,by simp [Mode.AtomicFor],apart g p⟩
    · change p ∈ (overlap g).writes (lane 0 0)
      simpa only [overlap,Function.update_of_ne diff] using wrote
    · change p ∈ (overlap g).writes (lane 0 1)
      simpa only [overlap,Function.update_self] using wrote
  · intro q hit
    refine ⟨access _ q ?_,by simp [Machine.trace,Launch.initial,InFlight,Transfer.pending]⟩
    simpa only [Job.launch,part,overlap,Function.update_of_ne diff] using hit
  · simp [Job.launch,Launch.initial,overlap,workers,Function.update_of_ne diff.symm]
    exact ⟨1,by decide,rfl⟩
  · intro q hit
    refine ⟨access _ q ?_,by
      simp [Machine.trace,Launch.initial,Occurrence.event?,InFlight,Transfer.pending]⟩
    simpa only [Job.launch,part,overlap,Function.update_self] using hit

#axiomsClean apart
/--
info: Trust assumptions used by apart:
  none
-/
#guard_msgs in
#print_trust_assumptions apart

#axiomsClean overlapping_scatter
/--
info: Trust assumptions used by overlapping_scatter:
  none
-/
#guard_msgs in
#print_trust_assumptions overlapping_scatter

end
end VeriTile.Bench.T06.HostShard.Stream.Sweep
