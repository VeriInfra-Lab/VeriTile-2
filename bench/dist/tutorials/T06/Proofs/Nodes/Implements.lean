import bench.dist.tutorials.T06.Proofs.Nodes.Outputs
import bench.dist.tutorials.T06.Proofs.Nodes.RaceFree
import bench.dist.tutorials.T06.Proofs.Nodes.Admission
import bench.dist.tutorials.T06.Proofs.Nodes.PacketEmission
import bench.dist.tutorials.T06.Proofs.Nodes.Progress

/-! #1860. The N-node schedule includes every K12 sender, all proxy
waits and all K13 or K14 CTAs. Local K10 execution is outside this launch. -/
namespace VeriTile.Bench.T06.Nodes.Grid
open VeriTile VeriTile.Dist VeriTile.Triton
open VeriTile.Tests.T05Pilot (Coordinate senders)
open VeriTile.Bench.T05.BF16
open VeriTile.Bench.T06.ShardReaders (offset index)
open VeriTile.Bench.T06.Nodes.Readers (output)

noncomputable section
variable {N L : Nat} {tma : Bool} {rows cols : Nat} {w : CellWrites} {init : DistState}
  {words : Fin (N*L) → Fin N → Fin (rows*cols) → Word}

/-- Every actual K12 send at a remote host iteration has the same
event as the pinned kernel. The strict embedding is shared by all offsets
of the same sender. It makes no delivery-order assumption. -/
theorem completed_k12_offsets {cs f}
    (run : Run (launch N L tma rows cols w) ((launch N L tma rows cols w).initial init) cs f)
    (done : Complete f) (r : Fin (N*L)) :
    ∃ p : Nat → Nat, StrictMono p ∧ ∀ i : Fin (N-1),
      Nodes.sourceCut r i rows cols = some (some (.initiate (Nodes.packet r i (rows*cols)))) ∧
      f.history[p i.val]? = some (.issued (Nodes.sender r)
        ⟨Nodes.sender r,.initiate (Nodes.packet r i (rows*cols)),.noValue⟩) := by
  obtain ⟨p,inc,hit⟩ := completed_events run done (Nodes.sender r)
  exact ⟨p,inc,fun i => ⟨emitted_general r i rows cols,hit _ _ (sender_script_at _ _ _ _ i)⟩⟩

theorem whole_grid_completes (valid : ValidInit rows cols init words) :
    Completes (launch N L tma rows cols w) init := by
  obtain ⟨cs,f,run,done⟩ := whole_grid_can_complete (tma := tma) (w := w) valid [] _ (.nil _)
  exact ⟨cs,f,run,done,whole_grid_drf valid.fresh cs f run⟩

theorem whole_grid_implements_all
    (valid : ValidInit rows cols init words) :
    let l := launch N L tma rows cols w
    ImplementsAll l init (fun f =>
      (∀ (r : Fin (N*L)) (v : Coordinate rows cols),
        readBF16 (f.mem.cell (output r (offset v))) =
          some (addWords ((senders (node r)).map fun n => words r n (index v)))) ∧
      (∀ p, (∀ r : Fin (N*L), p ≠ marker r) →
        (∀ (r : Fin (N*L)) (i : Fin (N-1)) (j : Fin (rows*cols)), p ≠ Nodes.dest r i (rows*cols) j) →
        (∀ (r : Fin (N*L)) (v : Coordinate rows cols), p ≠ output r (offset v)) →
        f.mem.cell p = init.cell p)) ∧
    CanCompleteFromEveryPrefix l init ∧ Completes l init := by
  dsimp only
  exact ⟨⟨⟨whole_grid_sound N L tma rows cols w, whole_grid_drf valid.fresh,
    fun _ _ run => whole_grid_no_fault valid run⟩,
    fun _ _ run done => completed_words run valid done⟩,
    whole_grid_can_complete valid, whole_grid_completes valid⟩

theorem whole_grid_implements_s7
    (x : GlobalWords N L rows cols) (value : GlobalValues N L rows cols)
    (finite : ∀ s d u, (x s d u).toRat? = some (value s d u))
    (localExact : LocalExact value)
    (nodeExact : NodeExact value)
    (composed : ComposedIntraNode rows cols x words)
    (valid : ValidInit rows cols init words) :
    let l := launch N L tma rows cols w
    ImplementsAll l init (fun f =>
      (∀ (r : Fin (N*L)) (v : Coordinate rows cols), observation f r v = some (reference value r v)) ∧
      (∀ p, (∀ r : Fin (N*L), p ≠ marker r) →
        (∀ (r : Fin (N*L)) (i : Fin (N-1)) (j : Fin (rows*cols)), p ≠ Nodes.dest r i (rows*cols) j) →
        (∀ (r : Fin (N*L)) (v : Coordinate rows cols), p ≠ output r (offset v)) →
        f.mem.cell p = init.cell p)) ∧
    CanCompleteFromEveryPrefix l init ∧ Completes l init := by
  dsimp only
  exact ⟨⟨⟨whole_grid_sound N L tma rows cols w, whole_grid_drf valid.fresh,
    fun _ _ run => whole_grid_no_fault valid run⟩,
    fun _ _ run done => completed_s7 x value finite localExact nodeExact composed run valid done⟩,
    whole_grid_can_complete valid, whole_grid_completes valid⟩

end

#axiomsClean completed_k12_offsets
/--
info: Trust assumptions used by completed_k12_offsets:
  none
-/
#guard_msgs in
#print_trust_assumptions completed_k12_offsets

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

end VeriTile.Bench.T06.Nodes.Grid

#stmtSurfaceSubset VeriTile.Bench.T06.Nodes.Grid.whole_grid_implements_all ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T05.BF16.addWords,
   VeriTile.Bench.T06.Nodes.Grid.ValidInit, VeriTile.Bench.T06.Nodes.Grid.launch,
   VeriTile.Bench.T06.Nodes.Grid.marker, VeriTile.Bench.T06.Nodes.Readers.output,
   VeriTile.Bench.T06.Nodes.dest, VeriTile.Bench.T06.Nodes.node, VeriTile.Bench.T06.ShardReaders.index,
   VeriTile.Bench.T06.ShardReaders.offset, VeriTile.Bench.T06.readBF16, VeriTile.Dist.Addr,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Machine.mem, VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Tests.T05Pilot.senders,
   VeriTile.Triton.MemCell]

#stmtSurfaceSubset VeriTile.Bench.T06.Nodes.Grid.whole_grid_implements_s7 ⊆
  [VeriTile.Bench.T05.BF16.Word, VeriTile.Bench.T06.Nodes.Grid.ComposedIntraNode,
   VeriTile.Bench.T06.Nodes.Grid.GlobalValues, VeriTile.Bench.T06.Nodes.Grid.GlobalWords,
   VeriTile.Bench.T06.Nodes.Grid.LocalExact, VeriTile.Bench.T06.Nodes.Grid.NodeExact,
   VeriTile.Bench.T06.Nodes.Grid.ValidInit, VeriTile.Bench.T06.Nodes.Grid.launch,
   VeriTile.Bench.T06.Nodes.Grid.marker, VeriTile.Bench.T06.Nodes.Grid.observation,
   VeriTile.Bench.T06.Nodes.Grid.reference, VeriTile.Bench.T06.Nodes.Readers.output,
   VeriTile.Bench.T06.Nodes.dest, VeriTile.Bench.T06.ShardReaders.offset, VeriTile.Dist.Addr,
   VeriTile.Dist.CanCompleteFromEveryPrefix, VeriTile.Dist.CellWrites, VeriTile.Dist.Completes,
   VeriTile.Dist.Config, VeriTile.Dist.Config.toMachine, VeriTile.Dist.DistState,
   VeriTile.Dist.DistState.cell, VeriTile.Dist.ImplementsAll, VeriTile.Dist.Launch,
   VeriTile.Dist.Machine.mem, VeriTile.Tests.T05Pilot.Coordinate, VeriTile.Triton.FP.Format.bf16,
   VeriTile.Triton.FP.Value.toRat?, VeriTile.Triton.MemCell]
