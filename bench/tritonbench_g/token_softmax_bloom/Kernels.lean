-- Source: VeriInfra-Lab/VeriTileBench@39f6669cd2d714c31940256a326b8b0373f5bb7f bench/tritonbench_g/token_softmax_bloom/Kernels.lean:1-7
-- Licence: MIT
-- Changes: unmodified copy; added provenance header
import bench.tritonbench_g.token_softmax_llama.Kernels

/-! Both complete Python bodies are identical to Llama's checked quotations.
The actual implementations are shared at that canonical source entry. -/
namespace VeriTile.Bench.Repairs.TokenSoftmaxBloom
abbrev indexCommutedSource := TokenSoftmaxLlama.KernelSource.indexCommutedKernel
end VeriTile.Bench.Repairs.TokenSoftmaxBloom
