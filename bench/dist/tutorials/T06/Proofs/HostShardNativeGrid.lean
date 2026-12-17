import bench.dist.tutorials.T06.Proofs.HostShardFrame
import bench.dist.tutorials.T06.Proofs.HostShardOrdered

/-! Unsigned #1531. One 2×2 native-flag schedule for either dispatch and
arbitrary shard dimensions. Stream.launch supplies the outer dispatch
boundaries. Sweep.threaded_grid (#2071) refines its aggregate local segments
by independent threads without changing the outer schedule. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist
open WholeGrid (GlobalWords GlobalValues LocalExact NodeExact)

def NativeWaits (f : Config Nat) : Prop :=
  ∀ r e t,
    let a := FullHost.k11Lane r e t
    .issued a (FullHost.acqEm a (FullHost.k11Start r e) 1) ∈ f.history ∧
    .issued a (FullHost.k11Wait r e t).1 ∈ f.history ∧
    ∀ lt : t.val < 2, .issued a (FullHost.k11Send r e ⟨t.val,lt⟩).1 ∈ f.history ∧
      .issued a (FullHost.k11Recv r e ⟨t.val,lt⟩).1 ∈ f.history

/-- The frame compares every reachable prefix with the initialized input.
Every completion observes all native rounds and the S7 result. Existence
of a continuation is separate from universal termination. -/
theorem native_grid (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState)
    (value : GlobalValues g.rows g.cols)
    (finite : ∀ q r u, (x q r u).toRat? = some (value q r u))
    (inner : LocalExact value) (outer : NodeExact value) :
    let l := launch g
    let m := boot g x ambient
    CanCompleteFromEveryPrefix l m ∧ Completes l m ∧
    (∀ cs f, Run l (l.initial m) cs f → Framed g m f) ∧
    ImplementsAll l m (fun f => NativeWaits f ∧ g.Output value f ∧ Framed g m f) := by
  intro l m
  obtain ⟨progress,all⟩ := ordered g x ambient value finite inner outer
  obtain ⟨cs,f,run,done⟩ := progress [] _ (.nil _)
  exact ⟨progress,⟨cs,f,run,done,all.1.2.1 cs f run⟩,fun _ _ r => frame_of_run r,
    all.1,fun _ _ r d => ⟨native_fired r d,all.2 _ _ r d,frame_of_run r⟩⟩

#axiomsClean native_grid
/--
info: Trust assumptions used by native_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions native_grid

end VeriTile.Bench.T06.HostShard.Stream
