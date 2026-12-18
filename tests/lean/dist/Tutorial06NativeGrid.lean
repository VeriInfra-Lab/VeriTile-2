import bench.dist.tutorials.T06.Proofs.HostShardThreadRun
import bench.dist.tutorials.T06.Proofs.HostShardOverlap
import bench.dist.tutorials.T06.Proofs.HostShardNativeGrid
import bench.dist.tutorials.T06.Proofs.HostShardDropAcquire
import bench.dist.tutorials.T06.Proofs.HostShardDropWorld
import tests.lean.dist.Tutorial06HostStream

/-! #1531. Public closed clients for both grids, including the two
independently reachable deletions. The readback probes the final cell. -/
namespace VeriTile.Tests.T06NativeGrid
open VeriTile.Dist VeriTile.Bench.T06 T06HostStream
open HostShard HostShard.Stream
open FullHostNegative (bf16ZeroAmbient sampleInputs sampleValues)
open FetchAddObservation (putCellWrites)
open VeriTile.Tests.T05Pilot (Coordinate)

def Exercise (g : Shape) (u : Coordinate g.rows g.cols) : Prop :=
  let l := launch g
  let m := boot g tensorWords bf16ZeroAmbient
  (CanCompleteFromEveryPrefix l m ∧ Completes l m ∧
    (∀ cs f, Run l (l.initial m) cs f → Framed g m f) ∧
    ImplementsAll l m (fun f => NativeWaits f ∧ g.Output vals f ∧ Framed g m f)) ∧
  (∃ cs f, Run l (l.initial m) cs f ∧ Complete f ∧ NativeWaits f ∧ g.Fired f.history ∧
    WholeGrid.observation f 3 u = some (10 : ℝ)) ∧
  (∃ cs f, Run (eraseK11Acquire g) ((eraseK11Acquire g).initial m) cs f ∧
    DataRace (eraseK11Acquire g) f.history) ∧
  (∃ cs f, Run (eraseWorld g) ((eraseWorld g).initial m) cs f ∧ Fault (eraseWorld g) f)

theorem exercise (g : Shape) (u : Coordinate g.rows g.cols) (i : Fin g.size)
    (lt : 1 < WholeGrid.numReaders g.tma g.rows g.cols) : Exercise g u := by
  have proof := native_grid g tensorWords bf16ZeroAmbient vals
    (fun q _ _ => by unfold tensorWords vals sampleInputs sampleValues; fin_cases q <;> decide +kernel)
    sample_inner sample_outer
  obtain ⟨cs,f,run,done,_⟩ := proof.2.1
  obtain ⟨fired,⟨waits,out⟩,_⟩ := proof.2.2.2.2 cs f run done
  refine ⟨proof,⟨cs,f,run,done,fired,waits,?_⟩,
    erased_k11_race _ _ _ i,erased_world_fault _ _ _ i lt⟩
  rw [out,ref_ten]

theorem flat_grid :
    Exercise ⟨Bool.false,2,3,putCellWrites⟩ (⟨1,by decide⟩,⟨2,by decide⟩) :=
  exercise _ _ ⟨5,by decide⟩ (by decide)

theorem tiled_grid :
    Exercise ⟨Bool.true,257,65,putCellWrites⟩ (⟨256,by decide⟩,⟨64,by decide⟩) :=
  exercise _ _ ⟨16704,by decide⟩ (by decide)

#axiomsClean exercise
/--
info: Trust assumptions used by exercise:
  none
-/
#guard_msgs in
#print_trust_assumptions exercise
#axiomsClean flat_grid
/--
info: Trust assumptions used by flat_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions flat_grid
#axiomsClean tiled_grid
/--
info: Trust assumptions used by tiled_grid:
  none
-/
#guard_msgs in
#print_trust_assumptions tiled_grid

/-! #2071. The 2×3 client uses two distinct, nonempty worker ranges in
each local sweep and reads the last coordinate after both native rounds. -/
open HostShard.Stream.Sweep

private def two : Shape := ⟨Bool.false,2,3,putCellWrites⟩

theorem two_threads :
    let g := two
    let l := launch g
    let m := boot g tensorWords bf16ZeroAmbient
    (∀ d : Stage, let j := workers g 0 1 d
      j.launch.start (lane 0 0) = some () ∧ j.launch.start (lane 0 1) = some () ∧
      (∃ p, p ∈ j.writes (lane 0 0)) ∧ (∃ p, p ∈ j.writes (lane 0 1)) ∧
      DRF j.launch m ∧ ∃ cs f, Run j.launch (j.launch.initial m) cs f ∧ Complete f) ∧
    (∃ cs f, ThreadRun g 1 (l.initial m) cs f ∧ Complete f ∧
      NativeWaits f ∧ g.Fired f.history ∧
      WholeGrid.observation (rows := g.rows) (cols := g.cols) f 3 (⟨1,by decide⟩,⟨2,by decide⟩) = some (10 : ℝ)) ∧
    ¬ DRF (overlap g).launch m := by
  intro g l m
  have proof := threaded_grid g 1 tensorWords bf16ZeroAmbient vals
    (fun q _ _ => by unfold tensorWords vals sampleInputs sampleValues; fin_cases q <;> decide +kernel)
    sample_inner sample_outer
  refine ⟨?_,?_,overlapping_scatter g (by decide) m⟩
  · intro d j
    have run := (independent g 0 1 d).refines m
    refine ⟨?_,?_,?_,?_,run.1,run.2.1⟩
    · simp [j,Job.launch,workers]; exact ⟨0,by decide,rfl⟩
    · simp [j,Job.launch,workers]; exact ⟨1,by decide,rfl⟩
    · cases d with
      | scatterRound e =>
        refine ⟨scatter (n := two.size) e (0,0,⟨0,by decide⟩),⟨(0,0,⟨0,by decide⟩),by fin_cases e <;> decide +kernel,rfl⟩,?_⟩
        fin_cases e <;> decide +kernel
      | early => exact ⟨result (n := two.size) 0 (0,⟨0,by decide⟩),⟨_,rfl⟩,by decide +kernel⟩
      | late => exact ⟨result (n := two.size) 1 (0,⟨0,by decide⟩),.inl ⟨_,rfl⟩,by decide +kernel⟩
    · cases d with
      | scatterRound e =>
        refine ⟨scatter (n := two.size) e (0,0,⟨5,by decide⟩),⟨(0,0,⟨5,by decide⟩),by fin_cases e <;> decide +kernel,rfl⟩,?_⟩
        fin_cases e <;> decide +kernel
      | early => exact ⟨result (n := two.size) 0 (0,⟨5,by decide⟩),⟨_,rfl⟩,by decide +kernel⟩
      | late => exact ⟨result (n := two.size) 1 (0,⟨5,by decide⟩),.inl ⟨_,rfl⟩,by decide +kernel⟩
  · obtain ⟨cs,f,run,done,_⟩ := proof.2.1
    obtain ⟨waits,⟨fired,out⟩,_⟩ := proof.2.2.1.2 cs f run done
    refine ⟨cs,f,(proof.2.2.2.2 cs f run).1,done,waits,fired,?_⟩
    rw [out,ref_ten]

#axiomsClean two_threads
/--
info: Trust assumptions used by two_threads:
  none
-/
#guard_msgs in
#print_trust_assumptions two_threads

end VeriTile.Tests.T06NativeGrid
