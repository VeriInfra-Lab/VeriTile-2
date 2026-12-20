import bench.nanogpt.equiv.Batch1.Common
import bench.nanogpt.equiv.Batch1.Embedding
import bench.nanogpt.equiv.Batch1.LayerNorm
import bench.nanogpt.equiv.Batch1.Linear
import bench.nanogpt.equiv.Batch1.GELU
import bench.nanogpt.equiv.Batch1.Residual

/-! # nanoGPT Batch-1 Triton ≡ TileLang Cross-Frontend Equivalence (`#222`)

Primary deliverable for VeriInfra-Lab/VeriTile-2 issue `#222` (`[K-N.25] Triton ≡ TileLang
consistency, batch 1`) and Coordinator Refill `7875211818`.

Proves frozen V2.1 `VeriTile.Equiv.CrossFrontendEquiv` (`original ≡[R] candidate` at
`R = RoundingModel.triv`) between the landed Triton and landed/stacked TileLang
implementations of all five nanoGPT Batch-1 kernel families through the shared base:

1. **Embedding** (`bench.nanogpt.equiv.Batch1.Embedding`):
   - `embedding_forward_crossFrontend_equiv` (Triton `Embedding.fwd` ≡ TileLang `Embedding.Tile.forwardKernel`),
   - `embedding_backward_crossFrontend_equiv` & `embedding_backward_schedule_equiv`
     (Triton `Embedding.bwd` atomic-add trace ≡ TileLang `Embedding.Tile.backwardKernel` across arbitrary CTA schedules),
   - Discriminating universal (`∀ P₂`) negatives:
     `neg_embedding_forward_no_pos_not_crossFrontend` and
     `neg_embedding_backward_store_scatter_not_crossFrontend`.
2. **LayerNorm** (`bench.nanogpt.equiv.Batch1.LayerNorm`):
   - `layernorm_forward_crossFrontend_equiv` (with & without bias),
   - `layernorm_backwardX_crossFrontend_equiv`,
   - `layernorm_backwardAffine_crossFrontend_equiv` (with & without bias),
   - Discriminating universal (`∀ P₂`) negatives:
     `neg_layernorm_forward_nobias_vs_bias_not_crossFrontend` and
     `neg_layernorm_backwardAffine_nobias_vs_bias_not_crossFrontend`.
3. **Linear** (`bench.nanogpt.equiv.Batch1.Linear`):
   - `linear_forward_crossFrontend_equiv` (nobias & bias, all storage dtypes, all `numStages`),
   - `linear_bwd_dx_crossFrontend_equiv`,
   - `linear_bwd_dw_crossFrontend_equiv`,
   - `linear_bwd_db_crossFrontend_equiv`,
   - Discriminating universal (`∀ P₂`) negatives:
     `neg_linear_forward_untransposed_w_not_crossFrontend`,
     `neg_linear_bwd_dx_wrong_trans_not_crossFrontend`,
     `neg_linear_bwd_dw_no_trans_not_crossFrontend`, and
     `neg_linear_bwd_db_clear_true_not_crossFrontend`.
4. **GELU** (`bench.nanogpt.equiv.Batch1.GELU`):
   - `gelu_forward_crossFrontend_equiv`,
   - `gelu_backward_crossFrontend_equiv`,
   - Discriminating universal (`∀ P₂`) negative:
     `neg_gelu_backward_drop_density_not_crossFrontend`.
5. **Residual** (`bench.nanogpt.equiv.Batch1.Residual`):
   - `residual_single_crossFrontend_equiv` (single-CTA block),
   - `residual_grid_crossFrontend_equiv` (whole-grid),
   - `residual_grid_agrees_with_ordinary_launch` (whole-grid agreement with landed ordinary launch & dropout-at-`p = 0`),
   - Discriminating universal (`∀ P₂`) negative:
     `neg_residual_single_sub_not_crossFrontend`.

**Claim class:** `proved on an abstract model` (exact real arithmetic via `RoundingModel.triv`,
no new floating-point rule — IEEE-754 bounds are tracked separately in `#1677`–`#1691`;
Linear TileLang pipelining uses unsigned `#102` `EraseGemm`/`LoopForm.erasePipelining`;
no GPU execution; UNSIGNED). See `bench/nanogpt/equiv/BATCH1_REPORT.md` for full audit details. -/
namespace VeriTile.Bench.NanoGPT.Equiv.Batch1

end VeriTile.Bench.NanoGPT.Equiv.Batch1
