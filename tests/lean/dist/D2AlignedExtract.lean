import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedExtract

/-! # D2 aligned V1 scan (#1530): source-arm and host allocation controls -/

namespace VeriTile.Tests.D2AlignedExtract
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Dist.Frontend.TritonDist
open VeriTile.Bench.AllToAllVdev2DOffset
open AlignedExtract ScanBridge

/-- D2:94–142 in program order. The second loop contains the indexed shuffle. -/
def alignedKinds : List (Option Kind) :=
  [none, some .ld, some .shflUp, some .shflUp, some .shflUp, some .shflUp, some .shflUp,
   some .st, some .sync, some .ld, some .shflUp, some .shflUp, some .shflUp, some .shflUp,
   some .shflUp, some .ld, none, some .shflIdx, some .st, some .sync, some .ld, some .st]

set_option maxRecDepth 10000 in
example :
    (v1AlignedFragment? (all_to_all_v_2d_kernel .bf16 "prof" "in" "out" "loc"
      "psum" "sig" "recv" "send" 16 2 2 32 Bool.true Bool.false)).map
      (fun (_, _, no) => kindsL (skL no)) = some alignedKinds := by
  rw [v1AlignedFragment_eq]
  decide +kernel

example : alignedKinds ≠ flatKinds := by decide

/-- Check that both waits precede the invalid tile's carry load and one-past-end store.
A guard that suppresses this tile would make the six-event projection fail. -/
example : Control.trace 2 64 6 8 Control.thirdTileShuffle =
    some [Control.arrival, Control.gate 1, Control.arrival, Control.gate 2,
      .access .load ⟨.global 0, "psum", 1⟩ (.atomic .gpu .relaxed),
      .access .store ⟨.global 0, "loc", Control.locSize 2⟩ (.atomic .gpu .relaxed)] :=
  (Control.invalidTile 8 Control.thirdTileShuffle).1

/-- The partial-sum write is from a valid tile and precedes the first barrier. -/
example : Control.trace 3 65 2 1 Control.thirdTileShuffle =
    some [.access .load ⟨.global 0, "out", 5⟩ (.atomic .gpu .relaxed),
          .access .store ⟨.global 0, "psum", Control.psumSize 3⟩ (.atomic .gpu .relaxed)] :=
  Control.shortPartialTable.1

/-- A claim that every projected store is in range fails for either host allocation. -/
def storesFit (ev : Option (List Event)) (region : RegionName) (len : Nat) : Prop :=
  ∀ i, Event.access .store ⟨.global 0, region, i⟩ (.atomic .gpu .relaxed) ∈ ev.getD [] → i < len

example : ¬ storesFit (Control.trace 2 64 6 8 Control.thirdTileShuffle) "loc" (Control.locSize 2) := by
  rw [(Control.invalidTile 8 Control.thirdTileShuffle).1]
  intro h
  exact (Nat.lt_irrefl 4) (h 4 (by decide))

example : ¬ storesFit (Control.trace 3 65 2 1 Control.thirdTileShuffle) "psum" (Control.psumSize 3) := by
  rw [Control.shortPartialTable.1]
  intro h
  exact (Nat.lt_irrefl 2) (h 2 (by decide))

end VeriTile.Tests.D2AlignedExtract
