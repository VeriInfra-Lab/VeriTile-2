-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/08-overlapping-gemm-reduce-scatter.py:263-284
-- Licence: MIT
-- Changes: transcribed to Lean; the source counter increment and conditional publication, isolated at the final tile.
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Triton.DSL.CallSignature
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.T08
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open scoped VeriTile.Dist.Frontend.TritonDist

def signature : CallSignature where
  pointers := [("counter_ptr", .i32), ("barrier_ptr", .i64)]
  scalars := [("offs_am", .integer), ("M_per_rank", .integer), ("num_ranks", .integer),
              ("N", .integer), ("rank", .integer)]
  constexpr := ["BLOCK_SIZE_M", "BLOCK_SIZE_N"]

/-- Executed after the descriptor writes on the final K tile. Runtime locals
    are the registers from the enclosing K19 GEMM, in its original order. -/
def publishLastTile (counter_ptr barrier_ptr : RegionName) (BLOCK_SIZE_M BLOCK_SIZE_N : Nat) : Body :=
  with_triton_signature signature in triton {
  counter_start = offs_am // M_per_rank
  counter_end = (offs_am + BLOCK_SIZE_M - 1) // M_per_rank
  counter_end = min(counter_end, num_ranks - 1)
  for counter_id in range(counter_start, counter_end + 1):
      m_start = M_per_rank * counter_id
      m_end = M_per_rank * (counter_id + 1) - 1
      tiled_m_start = m_start // BLOCK_SIZE_M
      tiled_m_end = m_end // BLOCK_SIZE_M
      tiled_m_size = tiled_m_end - tiled_m_start + 1
      tiled_n = tl.cdiv(N, BLOCK_SIZE_N)
      # `tiled_m_size * tiled_n` represents the total number of tiles within the rank.
      val = tl.atomic_add(counter_ptr + counter_id,
                          1,
                          sem="release",
                          scope="gpu")
      # If `val` is equal to `tiled_m_size * tiled_n - 1`, it means the current tile
      # is the last one to be completed for this rank.
      if val == tiled_m_size * tiled_n - 1:
          dl.notify(barrier_ptr + counter_id,
                    rank,
                    signal=1,
                    comm_scope="gpu")
}

private def gpuPublication : List Node → Bool
  | [.code _, .loop _ _ [.code _, .site update, .code _, .branch _ [.code _, .site ready] []]] =>
    match update.call, ready.call with
    | .extra (.memory _ none (.atomic .gpu .release) (.add _)), .dl (.notify _ _ _ .gpu .set) =>
      update.dest.isSome
    | _, _ => Bool.false
  | _ => Bool.false

theorem gpuLastTile (counter barrier : RegionName) (m n : Nat) :
    gpuPublication (publishLastTile counter barrier m n).nodes = Bool.true := rfl

#axiomsClean VeriTile.Bench.T08.gpuLastTile

end VeriTile.Bench.T08
