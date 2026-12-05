import bench.dist.tutorials.T06.Proofs.FourJudgment
import VeriTile.Dist.Spec.ReduceScatter

namespace VeriTile.Bench.T08.Overlap
open VeriTile.Triton VeriTile.Dist VeriTile.Bench.T05.BF16 VeriTile.Bench.T06
open VeriTile.Bench.T06.SignedOutputs

/-- Four ranks, one row and column per destination shard, arbitrary contraction
width. B is indexed by K because the output has a single column. -/
def products {k : Nat} (a : Fin 4 → Fin 4 → Fin k → Rat) (b : Fin 4 → Fin k → Rat) :
    Fin 4 → Fin 4 → Rat := fun q r => ∑ i, a q r i * b q i

def lhs {k : Nat} (a : Fin 4 → Fin 4 → Fin k → Rat) : RankTensor 4 (TileIndex [4*1,k]) :=
  fun q i => (a q ((@finProdFinEquiv 4 1).symm i.1).1 i.2.1 : ℝ)
def rhs {k : Nat} (b : Fin 4 → Fin k → Rat) : RankTensor 4 (TileIndex [k,1]) :=
  fun q i => (b q i.1 : ℝ)
def tree (r : Fin 4) (_ : TileIndex [1,1]) := VeriTile.Tests.T06Order.order (nodes := 2) (locals := 2) r

theorem reference_products {k} (a : Fin 4 → Fin 4 → Fin k → Rat) (b : Fin 4 → Fin k → Rat) (r : Fin 4) :
    reference (products a b) r = gemmReduceScatter tree (lhs a) (rhs b) r (0,0,()) := by
  rw [gemmReduceScatter_apply]
  apply congrArg (fun v : Fin 4 → ℝ => (tree r (0,0,())).eval v)
  funext q
  simp [products, tensor, lhs, rhs]

def words {k} (a : Fin 4 → Fin 4 → Fin k → Rat) (b : Fin 4 → Fin k → Rat) : LocalReduction.Inputs :=
  fun q r => FP.round .bf16 .ieeeValue (products a b q r)

/-- Consumer-side composition for precomputed, exactly representable GEMM shard
entries. The two-node model executes both source copy/reduction rounds, K20's
quoted inter-node puts, and the selected final reader at each rank. This interface starts
at the consumer's input snapshot; K19's overlapping publication is a separate
obligation. -/
theorem consumer_gemm_reduce_scatter {k} (a : Fin 4 → Fin 4 → Fin k → Rat)
    (b : Fin 4 → Fin k → Rat) (tma : Bool) (w : CellWrites) (ambient : DistState)
    (stored : ∀ q r, (words a b q r).toRat? = some (products a b q r))
    (inner : LocalExact (products a b)) (outer : NodeExact (products a b)) :
    ∃ s₀ s₁ p s, SourceStages.Execution tma (words a b) w (SourceStages.setup (words a b) ambient) s₀ s₁ p s ∧
      let m := SerialK12.late w (words a b) (SerialK12.early (words a b) s₁.mem)
      ImplementsAll (FourStream.launch tma w) m (fun f => ∀ r, observation f r =
        some (gemmReduceScatter tree (lhs a) (rhs b) r (0,0,()))) ∧
        Completes (FourStream.launch tma w) m := by
  simpa only [reference_products] using SourceStages.source_model tma (words a b) w ambient
    (products a b) stored inner outer

#axiomsClean reference_products
#axiomsClean consumer_gemm_reduce_scatter
#print_trust_assumptions consumer_gemm_reduce_scatter
end VeriTile.Bench.T08.Overlap
