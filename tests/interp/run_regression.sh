#!/usr/bin/env bash
# Run the compiled entry point against independently encoded version-1 tensor files.
set -euo pipefail
cd "$(dirname "$0")/../.."
lake build veritile-run
python3 -B tests/interp/test_seq_full.py
runner=.lake/build/bin/veritile-run
fixtures=tests/interp/fixtures
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

"$runner" --help
"$runner" --carrier fp32-basic --grid 2 VectorAdd "$fixtures/vector-x.tensor" \
  "$fixtures/vector-y.tensor" "$work/vector.tensor"
cmp "$work/vector.tensor" "$fixtures/vector-sum.tensor"

# Three programs exercise the two loop iterations with equal, decreasing and increasing logits.
"$runner" --carrier fp32-basic --grid 3,1,1 OnlineSoftmax "$fixtures/softmax-input.tensor" "$work/rows.tensor"
cmp "$work/rows.tensor" "$fixtures/softmax-output.tensor"

reject() {
  if "$runner" "$@"; then
    echo "Unexpected success: $*" >&2
    exit 1
  fi
}
# Source constants must match both the file shape and the actual launch.
reject --carrier fp32-basic --grid 2 --constexpr blockSize=4 --constexpr nElements=6 \
  FlatVectorAdd "$fixtures/flat-add-x.tensor" "$fixtures/flat-add-y.tensor" "$work/result.tensor"
reject --carrier fp32-basic --grid 1 --constexpr blockSize=4 --constexpr nElements=5 \
  FlatVectorAdd "$fixtures/flat-add-x.tensor" "$fixtures/flat-add-y.tensor" "$work/result.tensor"
reject --carrier fp32-basic --grid 3 --constexpr BLOCK_SIZE=3 \
  FloatDTypeAdd "$fixtures/float-add-x.tensor" "$fixtures/float-add-y.tensor" "$work/result.tensor"
reject --carrier fp32-basic --grid 3 --constexpr BLOCK_SIZE=2 --constexpr BLOCK_SIZE=2 \
  FloatDTypeAdd "$fixtures/float-add-x.tensor" "$fixtures/float-add-y.tensor" "$work/result.tensor"
reject --carrier fp32-basic --grid 2 --constexpr BLOCK_SIZE=2 \
  VectorAdd "$fixtures/vector-x.tensor" "$fixtures/vector-y.tensor" "$work/result.tensor"
reject --carrier missing --grid 2 VectorAdd "$fixtures/vector-x.tensor" "$fixtures/vector-y.tensor" "$work/vector.tensor"
reject --carrier fp32-basic --grid 2 Missing "$fixtures/vector-x.tensor" "$work/vector.tensor"
reject --carrier fp32-basic --grid 3 VectorAdd "$fixtures/vector-x.tensor" "$fixtures/vector-y.tensor" "$work/vector.tensor"
reject --carrier fp32-basic --grid 2 OnlineSoftmax "$fixtures/softmax-input.tensor" "$work/vector.tensor"
reject --carrier fp32-basic --grid 2 VectorAdd "$fixtures/vector-x.tensor" "$fixtures/softmax-input.tensor" "$work/vector.tensor"
reject --carrier fp32-basic --grid nope VectorAdd
reject --carrier fp32-basic --grid 2 VectorAdd "$fixtures/vector-x.tensor" "$work/vector.tensor"
python3 - "$fixtures/vector-x.tensor" "$work/uint32.tensor" <<'PYTHON'
import sys
from pathlib import Path
data = bytearray(Path(sys.argv[1]).read_bytes())
data[8] = 26  # valid uint32 tensor with the same width and shape
Path(sys.argv[2]).write_bytes(data)
PYTHON
reject --carrier fp32-basic --grid 2 VectorAdd "$work/uint32.tensor" "$fixtures/vector-y.tensor" "$work/vector.tensor"
head -c 17 "$fixtures/vector-x.tensor" > "$work/truncated.tensor"
reject --carrier fp32-basic --grid 2 VectorAdd "$work/truncated.tensor" "$fixtures/vector-y.tensor" "$work/vector.tensor"
cmp "$work/vector.tensor" "$fixtures/vector-sum.tensor"
mkdir "$work/destination"
reject --carrier fp32-basic --grid 2 VectorAdd "$fixtures/vector-x.tensor" "$fixtures/vector-y.tensor" "$work/destination"
shopt -s nullglob
leftovers=("$work"/destination.tmp.*)
(( ${#leftovers[@]} == 0 ))

# Compose the three actual SiLU stage executables from their predecessor's
# output files, and compare both intermediates and the final BF16 result.
mixed="$fixtures/tensor_examples"
silu=(--carrier binary64 --grid 2 --constexpr blockSize=2)
"$runner" "${silu[@]}" FusedSiLUGate "$mixed/silu-xReg.tensor" "$mixed/silu-gateReg.tensor" "$work/z.tensor"
cmp "$work/z.tensor" "$mixed/silu-zReg.tensor"
"$runner" "${silu[@]}" FusedSiLUActivation "$work/z.tensor" "$work/silu.tensor"
cmp "$work/silu.tensor" "$mixed/silu-siluReg.tensor"
"$runner" "${silu[@]}" FusedSiLUResidual "$work/silu.tensor" "$mixed/silu-residualReg.tensor" "$work/unfused.tensor"
cmp "$work/unfused.tensor" "$mixed/silu-outReg.tensor"

# Two result files become visible together. A failed repeat preserves both.
"$runner" --carrier binary64 --grid 1 --constexpr blockSize=4 --scalar rowStride=5 \
  Welford "$mixed/welford-row.tensor" "$work/stats"
cmp "$work/stats/meanReg.tensor" "$mixed/welford-mean.tensor"
cmp "$work/stats/varReg.tensor" "$mixed/welford-var.tensor"
reject --carrier binary64 --grid 1 --constexpr blockSize=4 --scalar rowStride=5 \
  Welford "$mixed/welford-row.tensor" "$work/stats"
reject --carrier binary64 --grid 2 --constexpr blockSize=4 --scalar rowStride=5 \
  Welford "$mixed/welford-row.tensor" "$work/invalid-stats"
reject --carrier binary64 --grid 1 --constexpr blockSize=4 \
  Welford "$mixed/welford-row.tensor" "$work/invalid-stats"
cmp "$work/stats/meanReg.tensor" "$mixed/welford-mean.tensor"
cmp "$work/stats/varReg.tensor" "$mixed/welford-var.tensor"
test ! -e "$work/invalid-stats"
leftovers=("$work"/stats.tmp.*)
(( ${#leftovers[@]} == 0 ))

# Source-rounded bindings enforce the actual launch extent, shapes and dtypes.
reject --carrier source-rounded --grid 1 --constexpr ncols=5 --constexpr BLOCK_N=4 \
  FusedSwiglu "$mixed/swiglu-x.tensor" "$mixed/swiglu-y.tensor" "$work/invalid-rounded.tensor"
reject --carrier source-rounded --grid 2 --constexpr ncols=6 --constexpr BLOCK_N=4 \
  FusedSwiglu "$mixed/swiglu-x.tensor" "$mixed/swiglu-y.tensor" "$work/invalid-rounded.tensor"
reject --carrier source-rounded --grid 2 --constexpr blockSize=4 \
  FloatDTypeSoftmax "$mixed/SoftmaxStable-output.tensor" "$work/invalid-rounded.tensor"
reject --carrier source-rounded --grid 2 --constexpr blockSize=4 \
  FloatDTypeSoftmax "$mixed/log-exp-input.tensor" "$work/invalid-rounded.tensor"
reject --carrier source-rounded --grid 2 --constexpr blockSize=4 \
  StableLogSumExp "$mixed/StableLogSumExp-input.tensor" "$work/invalid-rounded.tensor"
test ! -e "$work/invalid-rounded.tensor"

# Signed int64 / int32 inputs (including negative ignored_index=-100) and
# auto-derived typed FP32 inputs through veritile-run.
a2="$fixtures/family_a2"
ce1_flags=(--carrier binary64 --grid 2,1 --constexpr BLOCK_SIZE=4 --constexpr HAS_SMOOTHING=1
  --constexpr SPLIT=0 --scalar smoothing=0.25 --scalar lse_square_scale=0.125
  --scalar ignored_index=-100 --scalar total_classes=3 --scalar class_start_idx=2
  --scalar n_cols=3 --scalar n_rows=2 --scalar logits_row_stride=3)
"$runner" "${ce1_flags[@]}" cross_entropy1 "$a2/cross_entropy1-in-logits_ptr.tensor" \
  "$a2/cross_entropy1-in-labels_ptr.tensor" "$work/ce1"
cmp "$work/ce1/loss_ptr.tensor" "$a2/cross_entropy1-out-loss_ptr.tensor"
cmp "$work/ce1/lse_ptr.tensor" "$a2/cross_entropy1-out-lse_ptr.tensor"
reject "${ce1_flags[@]}" cross_entropy1 "$a2/cross_entropy1-in-logits_ptr.tensor" \
  "$a2/cross_entropy2-in-labels_ptr.tensor" "$work/ce1-bad"

ce2_flags=(--carrier binary64 --grid 2,1 --constexpr BLOCK_SIZE=4 --constexpr HAS_SMOOTHING=1
  --constexpr SPLIT=0 --scalar smoothing=0.25 --scalar logit_scale=2 --scalar lse_square_scale=0.125
  --scalar ignored_index=-100 --scalar total_classes=3 --scalar class_start_idx=2
  --scalar n_cols=3 --scalar n_rows=2 --scalar logits_row_stride=3)
"$runner" "${ce2_flags[@]}" cross_entropy2 "$a2/cross_entropy2-in-logits_ptr.tensor" \
  "$a2/cross_entropy2-in-labels_ptr.tensor" "$work/ce2"
cmp "$work/ce2/loss_ptr.tensor" "$a2/cross_entropy2-out-loss_ptr.tensor"
cmp "$work/ce2/lse_ptr.tensor" "$a2/cross_entropy2-out-lse_ptr.tensor"
cmp "$work/ce2/z_loss_ptr.tensor" "$a2/cross_entropy2-out-z_loss_ptr.tensor"
reject "${ce2_flags[@]}" cross_entropy2 "$a2/cross_entropy2-in-logits_ptr.tensor" \
  "$a2/cross_entropy1-in-labels_ptr.tensor" "$work/ce2-bad"

# Typed FP32 inputs (layer_norm_ops: all FP32 typed; token_softmax_llama: typed FP32 + int32).
ln_flags=(--carrier binary64 --grid 2 --constexpr IS_RMS_NORM=0 --constexpr BLOCK_N=8
  --constexpr HAS_RESIDUAL=1 --constexpr STORE_RESIDUAL_OUT=1 --constexpr HAS_BIAS=1
  --scalar stride_x_row=5 --scalar stride_y_row=5 --scalar stride_res_row=5
  --scalar stride_res_out_row=5 --scalar N=5 --scalar eps=1)
"$runner" "${ln_flags[@]}" layer_norm_ops "$a2/layer_norm_ops-in-X.tensor" \
  "$a2/layer_norm_ops-in-W.tensor" "$a2/layer_norm_ops-in-B.tensor" \
  "$a2/layer_norm_ops-in-RESIDUAL.tensor" "$work/ln_ops"
cmp "$work/ln_ops/Y.tensor" "$a2/layer_norm_ops-out-Y.tensor"
cmp "$work/ln_ops/RESIDUAL_OUT.tensor" "$a2/layer_norm_ops-out-RESIDUAL_OUT.tensor"
cmp "$work/ln_ops/Mean.tensor" "$a2/layer_norm_ops-out-Mean.tensor"
cmp "$work/ln_ops/Rstd.tensor" "$a2/layer_norm_ops-out-Rstd.tensor"

tok_flags=(--carrier binary64 --grid 2,2 --constexpr BLOCK_SIZE=4
  --scalar stride_start=1 --scalar stride_length=1 --scalar stride_logic_h=5
  --scalar stride_logic_bs=1 --scalar stride_prob_h=5 --scalar stride_prob_bs=1)
"$runner" "${tok_flags[@]}" token_softmax_llama "$a2/token_softmax_llama-in-Logics.tensor" \
  "$a2/token_softmax_llama-in-B_Start_Loc.tensor" "$a2/token_softmax_llama-in-B_Seqlen.tensor" \
  "$work/tok.tensor"
cmp "$work/tok.tensor" "$a2/token_softmax_llama-out-Prob_Out.tensor"

# Source-rounded A2 inputs whose per-op FP32 rounding diverges from binary64.
"$runner" --carrier source-rounded --grid 2 --constexpr BLOCK_SIZE=4 --scalar n_elements=5 \
  kldiv_compute "$a2/kldiv_compute-normal-in-x_ptr.tensor" \
  "$a2/kldiv_compute-normal-in-y_ptr.tensor" "$work/kldiv-normal.tensor"
cmp "$work/kldiv-normal.tensor" "$a2/kldiv_compute-normal-out-output_ptr.tensor"
reject --carrier binary64 --grid 2 --constexpr BLOCK_SIZE=4 --scalar n_elements=5 \
  kldiv_compute "$a2/kldiv_compute-normal-in-x_ptr.tensor" \
  "$a2/kldiv_compute-normal-in-y_ptr.tensor" "$work/kldiv-bad.tensor"

"$runner" --carrier source-rounded --grid 2,2 --constexpr N_SIZE=5 --constexpr eps=1 \
  --constexpr BLOCK_N_SIZE=4 --scalar stride_x_batch=10 --scalar stride_x_m=5 \
  --scalar stride_x_k=1 --scalar stride_rms_w=1 --scalar stride_out_batch=10 \
  --scalar stride_out_m=5 --scalar stride_out_k=1 rmsnorm_implementation \
  "$a2/rmsnorm_implementation-normal-in-x_ptr.tensor" \
  "$a2/rmsnorm_implementation-normal-in-rms_w_ptr.tensor" "$work/rms-normal.tensor"
cmp "$work/rms-normal.tensor" "$a2/rmsnorm_implementation-normal-out-out_ptr.tensor"
reject --carrier binary64 --grid 2,2 --constexpr N_SIZE=5 --constexpr eps=1 \
  --constexpr BLOCK_N_SIZE=4 --scalar stride_x_batch=10 --scalar stride_x_m=5 \
  --scalar stride_x_k=1 --scalar stride_rms_w=1 --scalar stride_out_batch=10 \
  --scalar stride_out_m=5 --scalar stride_out_k=1 rmsnorm_implementation \
  "$a2/rmsnorm_implementation-normal-in-x_ptr.tensor" \
  "$a2/rmsnorm_implementation-normal-in-rms_w_ptr.tensor" "$work/rms-bad.tensor"

# Exercise spec declarations against the registry in this binary.
python3 tests/interp/check_example_bindings.py
