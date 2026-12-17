import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedIndices
import bench.dist.moe.all_to_all_vdev_2d_offset.Proofs.AlignedLaunch

/-! #1530. The launch fixes laneid to threadId % 32. Its shuffle
function is arbitrary at all keys outside the A16 calls below. -/

namespace VeriTile.Bench.AllToAllVdev2DOffset.AlignedOracle
open VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.WarpPremise
open ScanExtract ScanI32 ScanExec AlignedRows AlignedExec

def withShuffle (sh : AlignedLaunch.Shuffle) : WarpPremiseOracle :=
  ⟨fun _ t _ => t % 32, sh⟩

/-- One value contract for all three shuffle loops. At step 11+k the
operands are computed from this same oracle's previous k answers. Each
premise is conditional on representable inputs. No barrier edge is supplied. -/
structure Keys (b : Bool) (A : Nat) (x : Fin 32 → WarpVec Int)
    (sh : AlignedLaunch.Shuffle) : Prop where
  first : ∀ w : Fin 32, ∀ j < 5, CudaShflUpWarpStepI32 w.val
    ((scanLayout b).siteBase + 19 + 5 + j) (1 + j) (2 ^ j)
    (windowSumInt j (x w)) (withShuffle sh)
  totals : ∀ j < 5, CudaShflUpWarpStepI32 0
    ((scanLayout b).siteBase + 19 + 13 + j) (6 + j) (2 ^ j)
    (windowSumInt j (sums x)) (withShuffle sh)
  adjust : ∀ k : Fin 32, IndexStepI32 (withShuffle sh) (site b) (11 + k.val) k
    (rows A (withShuffle sh) (site b) 11 (raw x) k.val)

/-- The same choice of shuffle answers is threaded through all cuts. -/
class Reading (b : Bool) (A : Nat) (x : Fin 32 → WarpVec Int) where
  sh : AlignedLaunch.Shuffle
  keys : Keys b A x sh

def Reading.values {b : Bool} {A : Nat} {x : Fin 32 → WarpVec Int}
    (r : Reading b A x) := withShuffle r.sh

theorem canonical_keys (b : Bool) (A : Nat) (x : Fin 32 → WarpVec Int) :
    Keys b A x (oracle b x A).shuffle := by
  refine ⟨fun w => stages b x w A, second_stages b x A, ?_⟩
  intro k _ l
  change (oracle b x A).shuffle .index (site b) l.val (11 + k.val) =
    rows A (oracle b x A) (site b) 11 (raw x) k.val k
  rw [AlignedBatch.broadcast, AlignedBatch.future _ _ _ le_rfl]

/-- The original numerical witness remains available to concrete clients.
Generic results take a local Reading and never use this default. -/
instance (priority := low) canonical (b : Bool) (A : Nat) (x : Fin 32 → WarpVec Int) :
    Reading b A x := ⟨(oracle b x A).shuffle, canonical_keys b A x⟩

#axiomsClean canonical_keys
/--
info: Trust assumptions used by canonical_keys:
  none
-/
#guard_msgs in
#print_trust_assumptions canonical_keys

end VeriTile.Bench.AllToAllVdev2DOffset.AlignedOracle
