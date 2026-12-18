import bench.dist.tutorials.T06.Proofs.Symbolic.Outputs
import bench.dist.tutorials.T06.Proofs.Symbolic.RaceFree
import bench.dist.tutorials.T06.Proofs.Symbolic.Roster
import bench.dist.tutorials.T06.Proofs.Symbolic.Progress

/-! #1811. The two-node schedule includes every K12 sender, all proxy
waits and all K13 or K14 CTAs. Local K10 execution is outside this launch. -/
namespace VeriTile.Bench.T06.Symbolic.Grid
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (offset index)
open VeriTile.Bench.T06.Symbolic.Readers (output)

noncomputable section
variable {L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {srcWords ownWords : Fin (2*L) → Fin (rows*cols) → Word}

theorem whole_grid_completes (valid : ValidInit rows cols init srcWords ownWords) :
    Completes (launch L tma rows cols w) init := by
  obtain ⟨cs,f,run,done⟩ := whole_grid_can_complete (tma := tma) (w := w) valid [] _ (.nil _)
  exact ⟨cs,f,run,done,whole_grid_drf valid.fresh cs f run⟩

theorem whole_grid_implements_all
    (valid : ValidInit rows cols init srcWords ownWords) :
    let l := launch L tma rows cols w
    ImplementsAll l init (fun f =>
      (∀ (r : Fin (2*L)) (v : Coordinate rows cols),
        readBF16 (f.mem.cell (output r (offset v))) =
          some (addWords [srcWords (peer r) (index v), ownWords r (index v)])) ∧
      (∀ p, (∀ r : Fin (2*L), p ≠ marker r) →
        (∀ (r : Fin (2*L)) (j : Fin (rows*cols)), p ≠ Symbolic.dest r (rows*cols) j) →
        (∀ (r : Fin (2*L)) (v : Coordinate rows cols), p ≠ output r (offset v)) →
        f.mem.cell p = init.cell p)) ∧
    CanCompleteFromEveryPrefix l init ∧ Completes l init := by
  dsimp only
  exact ⟨⟨⟨whole_grid_sound L tma rows cols w, whole_grid_drf valid.fresh,
    fun _ _ run => whole_grid_no_fault valid run⟩,
    fun _ _ run done => completed_words run valid done⟩,
    whole_grid_can_complete valid, whole_grid_completes valid⟩

theorem whole_grid_implements_s7
    (x : GlobalWords L rows cols) (value : GlobalValues L rows cols)
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    (nodeExact : NodeExact value)
    (composed : ComposedIntraNode rows cols x init srcWords ownWords) :
    let l := launch L tma rows cols w
    ImplementsAll l init (fun f =>
      (∀ (r : Fin (2*L)) (v : Coordinate rows cols), observation f r v = some (reference value r v)) ∧
      (∀ p, (∀ r : Fin (2*L), p ≠ marker r) →
        (∀ (r : Fin (2*L)) (j : Fin (rows*cols)), p ≠ Symbolic.dest r (rows*cols) j) →
        (∀ (r : Fin (2*L)) (v : Coordinate rows cols), p ≠ output r (offset v)) →
        f.mem.cell p = init.cell p)) ∧
    CanCompleteFromEveryPrefix l init ∧ Completes l init := by
  dsimp only
  have valid := composed.valid
  exact ⟨⟨⟨whole_grid_sound L tma rows cols w, whole_grid_drf valid.fresh,
    fun _ _ run => whole_grid_no_fault valid run⟩,
    fun _ _ run done => completed_s7 x value finite localExact nodeExact composed run done⟩,
    whole_grid_can_complete valid, whole_grid_completes valid⟩

end

#axiomsClean whole_grid_completes
/--
info: Trust assumptions used by whole_grid_completes:
  none
-/
#guard_msgs in
#print_trust_assumptions whole_grid_completes

#axiomsClean whole_grid_implements_all
/--
info: Trust assumptions used by whole_grid_implements_all:
  none
-/
#guard_msgs in
#print_trust_assumptions whole_grid_implements_all

#axiomsClean whole_grid_implements_s7
/--
info: Trust assumptions used by whole_grid_implements_s7:
  none
-/
#guard_msgs in
#print_trust_assumptions whole_grid_implements_s7

end VeriTile.Bench.T06.Symbolic.Grid

#stmtSurfaceSubset VeriTile.Bench.T06.Symbolic.Grid.whole_grid_implements_all ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T05.BF16.addWords,
   VeriTile.Bench.T06.ShardReaders.index, VeriTile.Bench.T06.ShardReaders.offset,
   VeriTile.Bench.T06.Symbolic.Grid.ValidInit, VeriTile.Bench.T06.Symbolic.Grid.launch,
   VeriTile.Bench.T06.Symbolic.Grid.marker, VeriTile.Bench.T06.Symbolic.Readers.output,
   VeriTile.Bench.T06.Symbolic.dest, VeriTile.Bench.T06.Symbolic.peer, VeriTile.Bench.T06.readBF16,
   VeriTile.Dist.Addr, VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites,
   VeriTile.Dist.Completes, VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine,
   VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell, VeriTile.Dist.ImplementsAll,
   VeriTile.Dist.Launch, VeriTile.Dist.Machine.mem, VeriTile.Tests.T05Pilot.Coordinate,
   VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.T06.Symbolic.Grid.whole_grid_implements_s7 ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T06.ShardReaders.offset,
   VeriTile.Bench.T06.Symbolic.Grid.ComposedIntraNode, VeriTile.Bench.T06.Symbolic.Grid.GlobalValues,
   VeriTile.Bench.T06.Symbolic.Grid.GlobalWords, VeriTile.Bench.T06.Symbolic.Grid.LocalExact,
   VeriTile.Bench.T06.Symbolic.Grid.NodeExact, VeriTile.Bench.T06.Symbolic.Grid.launch,
   VeriTile.Bench.T06.Symbolic.Grid.marker, VeriTile.Bench.T06.Symbolic.Grid.observation,
   VeriTile.Bench.T06.Symbolic.Grid.reference, VeriTile.Bench.T06.Symbolic.Readers.output,
   VeriTile.Bench.T06.Symbolic.dest, VeriTile.Dist.Addr, VeriTile.Dist.CanCompleteFromEveryPrefix,
   VeriTile.Dist.CellWrites, VeriTile.Dist.Completes, VeriTile.Dist.Config,
   VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState, VeriTile.Dist.DistState.cell,
   VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch, VeriTile.Dist.Machine.mem,
   VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Triton.FP.Format.bf16, VeriTile.Triton.FP.Value.toRat?,
   VeriTile.Triton.MemCell]
