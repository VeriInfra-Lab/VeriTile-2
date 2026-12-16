-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/bgmv_expand_slice/Proofs/Support/Definitions.lean:1-11
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import bench.tritonbench_g.bgmv_expand_slice.Proofs.Sources.Kernels
namespace VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked
open VeriTile.Triton
abbrev Call := VeriTile.Bench.Repairs.BgmvExpandSlice.Call
namespace Kernels

abbrev hostCast := VeriTile.Bench.Repairs.BgmvExpandSlice.Kernels.hostCast
abbrev Primary := VeriTile.Bench.Repairs.BgmvExpandSlice.Kernels.Primary
abbrev split_length := VeriTile.Bench.Repairs.BgmvExpandSlice.Kernels.split_length
end Kernels
end VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked
