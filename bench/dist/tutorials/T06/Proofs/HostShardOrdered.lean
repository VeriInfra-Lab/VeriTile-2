import bench.dist.tutorials.T06.Proofs.HostShardDRF
import bench.dist.tutorials.T06.Proofs.HostShardFired
import bench.dist.tutorials.T06.Proofs.HostShardProgress

/-! Unsigned #1612. The host markers encode the source order listed in
the T06 report. The progress and safety statements need no numeric bounds. -/
namespace VeriTile.Bench.T06.HostShard.Stream
open VeriTile.Dist
open WholeGrid (GlobalWords GlobalValues LocalExact NodeExact)

theorem safe (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState) :
    Safe (launch g) (boot g x ambient) :=
  ⟨sound g, ordered_drf g x ambient, fun _ _ run => no_fault run⟩

/-- Every prefix has a completing continuation. On every completion the
reader and world waits fire, the K12 senders issue and every output agrees
with the reference. The numeric premises concern only the BF16 computation. -/
theorem ordered (g : Shape) (x : GlobalWords g.rows g.cols) (ambient : DistState)
    (value : GlobalValues g.rows g.cols)
    (finite : ∀ q r u, (x q r u).toRat? = some (value q r u))
    (inner : LocalExact value) (outer : NodeExact value) :
    CanCompleteFromEveryPrefix (launch g) (boot g x ambient) ∧
      ImplementsAll (launch g) (boot g x ambient) (g.Output value) :=
  ⟨can_complete g x ambient, safe g x ambient, fun _ _ run done =>
    all_outputs g x ambient value finite inner outer run done⟩

#axiomsClean safe
#print_trust_assumptions safe
#axiomsClean ordered
#print_trust_assumptions ordered

end VeriTile.Bench.T06.HostShard.Stream
