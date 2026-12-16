import bench.dist.tutorials.T03.Proofs.HostOverlapSound
import bench.dist.tutorials.T03.Proofs.HostOverlapOrder
import bench.dist.tutorials.T03.Proofs.HostOverlapSafety
import bench.dist.tutorials.T03.Proofs.HostPacketValues
import bench.dist.tutorials.T03.Proofs.HostRace

/-! #1433: three rows signed 2026-12-16. One grid for K3 (false) and K4 (true), including
two adjacent calls. The host supplies the local slices in both data
banks, distinct old word values and zeroed control markers. The extra
control words encode local stream and CTA handoffs, not a global barrier.
No result for reuse of a physical bank by three or more calls. -/
namespace VeriTile.Bench.T03.RoundOrder.Grid
open VeriTile.Dist VeriTile.Triton
noncomputable section
variable {n l rounds threads width : Nat} {k4 : Bool} {reach : ShmemReach} {w : CellWrites}
  {m : DistState} {x : Source n l width}

local notation "L" => launch n l rounds k4 width threads reach w

/-- Every gathered byte in every call, including the local slices. -/
def Result (rounds : Nat) (x : Source n l width) (f : Config Nat) : Prop :=
  ∀ (q : Fin rounds) (d r : Fin (n*l)) (i : Fin width),
    ((f.mem.cell (addr width q (finProdFinEquiv.symm d) (finProdFinEquiv.symm r) i)).readAs .int).map
      (fun z => (z : ℝ)) = some (allGather (tensor (input x q)) d (finProdFinEquiv (r,i),()))

private theorem old_ne (fresh : Fresh (n:=n) (l:=l) rounds m)
    (q : Fin rounds) (p : Pair n l) : (m.cell (word q p)).readAs .nat ≠ some (count q) := by
  obtain ⟨_,read,ne⟩ := fresh q p
  exact fun eq => ne (Option.some.inj (read.symm.trans eq))

/-- The launch is safe, every reachable prefix respects the round order,
and each such prefix has a completing continuation. The coverage bound is
needed for the round-order projection. -/
theorem grid_prefixes (small : rounds ≤ 2) (cover : n*l ≤ threads)
    (zero : MarkerZero (n:=n) (l:=l) rounds m) (fresh : Fresh (n:=n) (l:=l) rounds m) :
    Safe L m ∧ (∀ cs f, Run L ((L).initial m) cs f →
      Closed k4 (project n l rounds k4 width f.history)) ∧ CanCompleteFromEveryPrefix L m :=
  ⟨⟨grid_sound,grid_drf small (old_ne fresh),fun _ _ run => no_fault run grid_sound small zero fresh⟩,
    fun _ _ run => closed run small cover zero fresh,can_complete grid_sound small zero fresh⟩

theorem grid_implementsAll (small : rounds ≤ 2) (cover : n*l ≤ threads)
    (init : Sources rounds x m)
    (zero : MarkerZero (n:=n) (l:=l) rounds m) (fresh : Fresh (n:=n) (l:=l) rounds m) :
    ImplementsAll L m (Result rounds x) :=
  ⟨(grid_prefixes small cover zero fresh).1,
    fun _ _ run => gathered run small init (old_ne fresh)⟩

theorem grid_canCompleteFromEveryPrefix (small : rounds ≤ 2) (cover : n*l ≤ threads)
    (zero : MarkerZero (n:=n) (l:=l) rounds m) (fresh : Fresh (n:=n) (l:=l) rounds m) :
    CanCompleteFromEveryPrefix L m :=
  (grid_prefixes small cover zero fresh).2.2

theorem grid_completes (small : rounds ≤ 2) (cover : n*l ≤ threads)
    (zero : MarkerZero (n:=n) (l:=l) rounds m) (fresh : Fresh (n:=n) (l:=l) rounds m) :
    Completes L m := by
  obtain ⟨safe,_,progress⟩ := grid_prefixes (k4:=k4) (width:=width) (w:=w) (reach:=reach)
    small cover zero fresh
  obtain ⟨cs,f,run,done⟩ := progress _ _ (.nil _)
  exact ⟨cs,f,run,done,safe.2.1 _ _ run⟩

#axiomsClean grid_prefixes
#print_trust_assumptions grid_prefixes
#axiomsClean grid_implementsAll
#print_trust_assumptions grid_implementsAll
#axiomsClean grid_canCompleteFromEveryPrefix
#print_trust_assumptions grid_canCompleteFromEveryPrefix
#axiomsClean grid_completes
#print_trust_assumptions grid_completes
end
end VeriTile.Bench.T03.RoundOrder.Grid

#stmtSurfaceSubset VeriTile.Bench.T03.RoundOrder.Grid.grid_implementsAll ⊆
  [VeriTile.Bench.T03.RoundOrder.Grid.Fresh, VeriTile.Bench.T03.RoundOrder.Grid.MarkerZero,
   VeriTile.Bench.T03.RoundOrder.Grid.Result, VeriTile.Bench.T03.RoundOrder.Grid.Sources,
   VeriTile.Bench.T03.RoundOrder.Grid.launch, VeriTile.Bench.T03.RoundOrder.Source,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DistState, VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.T03.RoundOrder.Grid.grid_completes ⊆
  [VeriTile.Bench.T03.RoundOrder.Grid.Fresh, VeriTile.Bench.T03.RoundOrder.Grid.MarkerZero,
   VeriTile.Bench.T03.RoundOrder.Grid.launch, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.DistState, VeriTile.Dist.ShmemReach]

#stmtSurfaceSubset VeriTile.Bench.T03.RoundOrder.Grid.grid_canCompleteFromEveryPrefix ⊆
  [VeriTile.Bench.T03.RoundOrder.Grid.Fresh, VeriTile.Bench.T03.RoundOrder.Grid.MarkerZero,
   VeriTile.Bench.T03.RoundOrder.Grid.launch, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.DistState, VeriTile.Dist.ShmemReach]
