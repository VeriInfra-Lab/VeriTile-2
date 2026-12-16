-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/lightning_attention/Proofs/Sources/Kernels.lean:1-10
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import VeriTile.Triton.DSL
import VeriTile.Triton.Source
import VeriTile.Triton.Float.Structural
import VeriTile.Meta.StatementAudit
namespace VeriTile.Bench.Repairs.LightningAttention
open VeriTile.Triton
structure Parameters where
  (B H N D E BT BM NT CB NC : Nat)

end VeriTile.Bench.Repairs.LightningAttention
