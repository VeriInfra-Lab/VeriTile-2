import bench.dist.tutorials.T04.Proofs.QuantSafety

/-! Clients of the K8/K9 memory-safety theorems (#1290) at the host launch of
T04:410–426 (`BM = 16`, `FP8_GSIZE = 128`), and the concrete out-of-bounds
store of the pinned K8 for `m = 17`, `N = 256`. -/

namespace VeriTile.Tests.Tutorial04QuantSafety
open VeriTile VeriTile.Triton VeriTile.Dist VeriTile.Bench.T04
open VeriTile.Bench.T04.Proofs.QuantSafety

/-- K9 at the host constants: every access of every program stays in the host tensors. -/
theorem dequant_host (out input scales : RegionName) (N m : Nat) (s : BlockState)
    (hm : s.regs .int [] "m" = some (Tile.scalar (m : Int))) :
    ∀ c ∈ cells (stmtsFoot (_dequant_kernel out input scales N 128 16).toAlgKernel.body s),
      (c.1 = input ∧ c.2 < m * N) ∨ (c.1 = scales ∧ c.2 < m * (N / 128)) ∨ (c.1 = out ∧ c.2 < m * N) :=
  dequant_memory_safe out input scales N 128 16 m s hm

/-- Fixed K8 at the host constants. -/
theorem quant_fixed_host (out outScale t : RegionName) (N m : Nat) (s : BlockState)
    (hm : s.regs .int [] "m" = some (Tile.scalar (m : Int))) :
    ∀ c ∈ cells (stmtsFoot (_quant_kernel_fixed out outScale t N 128 16).toAlgKernel.body s),
      (c.1 = t ∧ c.2 < m * N) ∨ (c.1 = outScale ∧ c.2 < m * (N / 128)) ∨ (c.1 = out ∧ c.2 < m * N) :=
  quant_fixed_memory_safe out outScale t N 128 16 m s hm

/-- `m = 17` rows, `N = 256`: `out_scale` holds `17 * 2 = 34` scales, and program 1 of the
pinned K8 (launched: `cdiv(17, 16) = 2`) writes `out_scale[34]`. -/
theorem quant_m17 (out outScale t : RegionName) (s : BlockState)
    (hm : s.regs .int [] "m" = some (Tile.scalar (17 : Int))) (hp : s.pids 0 = 1) :
    1 < (17 + 16 - 1) / 16 ∧
      (outScale, 34) ∈ (stmtsFoot (_quant_kernel out outScale t 256 128 16).toAlgKernel.body s).2 :=
  ⟨by decide, quant_stores_past_out_scale out outScale t 256 128 16 17 s (by simpa using hm) hp
    (by decide) (by decide) (by decide)⟩

/-- The same run violates the bound the fixed kernel meets. -/
theorem quant_m17_not_safe (out outScale t : RegionName) (s : BlockState)
    (hm : s.regs .int [] "m" = some (Tile.scalar (17 : Int))) (hp : s.pids 0 = 1)
    (ht : outScale ≠ t) (ho : outScale ≠ out) :
    ¬ AccessesWithin (k8Ok out outScale t 256 128 17) (_quant_kernel out outScale t 256 128 16).toAlgKernel.body s :=
  quant_not_memory_safe out outScale t 256 128 16 17 s (by simpa using hm) hp (by decide) (by decide) (by decide) ht ho

/-- A multiple of `BM` launches no program `m / BM`: the pinned kernel's overrun needs `m % 16 ≠ 0`. -/
example : ¬ (32 / 16 < (32 + 16 - 1) / 16) := by decide

#axiomsClean dequant_host
#axiomsClean quant_fixed_host
#axiomsClean quant_m17
#axiomsClean quant_m17_not_safe

end VeriTile.Tests.Tutorial04QuantSafety
