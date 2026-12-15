# Mismatch review for seq-full-001

[Issue #139](https://github.com/VeriInfra-Lab/VeriTile-2/issues/139) · [Reviewed measurements](https://github.com/VeriInfra-Lab/VeriTile-2/blob/572a360d8803936685db098606ecb1cca991ee1b/experiments/interp_gpu/reports/seq-full-001.md#mismatched-tensors) · [Raw return](https://github.com/VeriInfra-Lab/VeriTile-2/tree/abcd7c26db5e0516fa748fe4754fcfa16750102f/results/seq-full-001)

**The batch still fails.** The two pages below account for all 40 failing
tensors in 32 cases across 26 tasks. I and T are the labels in the original
report; the owner renamed T to TF32. They partition tensors. One task occurs on both pages. The owner can
accept or redirect each proposal independently. Neither proposal changes a
verdict, threshold, signed rule or interpreter operation.

**Owner decision (owner list 34, 2026-12-15, #139).** Both proposals are
accepted, and T is renamed TF32. No new tickets: the range overflows of page
I go to #1678, its per-step rounded accumulations to #1677 and its fused
multiply-adds to #1680; TF32 goes to #1681. The verdicts and thresholds are
unchanged.

The three missing outputs of `B1/rms_rbe_matmul_rotary` are outside these
classes. Compilation rejected the integer base of a floating power. Test
a floating specialization in a new request. Until then that task remains
incomplete. No measured mismatch requires a footprint, exact-integer or
unspecified-order explanation. The stricter diagnostic alone does not count
as a failure here.

## I — Intermediate range and exceptional values

**Keep as an interpreter gap.** All 30 affected cases use special inputs.
Across 35 tensors, 1,995 cells disagree on NaN or signed infinity. Eight
finite errors come from normalization. The [carrier](../../../VeriTile/Interp/Carrier/Float.lean#L90-L129)
can keep a finite intermediate through an operation that overflows at source
width. Casting at final storage alone misses that distinction.

For example, `chunk_bwd_dqkg` rounds a last diagonal dot near −6.04435e38
in the FP32 control. Scaling by 0.4375 comes too late to recover a finite
value. At `dk[656]` the H800 returned negative infinity and the reference
returned −4.88038e37. In `streamk_matmul`, even an FP32 control retains
negative infinity at `C[16]`. Flushing the subnormal multiplier to zero
instead reproduces the observed NaN.

Each row identifies a suspected difference to test. The
[scalar controls](https://github.com/VeriInfra-Lab/VeriTile-2/blob/572a360d8803936685db098606ecb1cca991ee1b/experiments/interp_gpu/reports/seq-full-001.md#special-inputs)
give compatible explanations for this run. They do not identify unique
compiler lowerings.

| Assignment task | Tensors | Cells | Operation to isolate |
| --- | ---: | ---: | --- |
| `bgmv_shrink_kernel` | 1 | 2 | Half product before scaling |
| `chunk_bwd_dqkg` | 1 | 2 | Last diagonal dot before scaling |
| `chunk_delta_fwd` | 1 | 17 | Dot accumulation before subtraction |
| `chunk_gate_recurrence` | 1 | 1829 | Fused recurrence from O[8194] |
| `chunk_gated_attention` | 1 | 1 | Triangular dot accumulation |
| `chunk_gla_fwd` | 1 | 1 | Opposite overflows in the split schedule |
| `chunk_linear_attn` | 1 | 2 | Dot state crossing row 64 |
| `chunk_retention` | 2 | 4 | Decay before dot and state transfer |
| `chunk_retention_ops` | 1 | 1 | Updated state across the tile boundary |
| `diag_ssm_triton` | 5 | 19 | Real and complex product grouping |
| `fast_rope_embedding` | 1 | 4 | Rounded product in backward rotation |
| `fifth_order_sph_harmonics` | 1 | 9 | Powers before cancellation |
| `fused_recurrent_delta` | 1 | 2 | Initial overflow in backward state |
| `fused_recurrent_hgrn` | 2 | 7 | Fused recurrence step |
| `fused_recurrent_retention` | 1 | 8 | Decayed state and key-value products |
| `fused_rwkv6_kernel` | 2 | 54 | Exponential, updates and reduction |
| `geglu_tanh_triton` | 1 | 2 | Quadratic and upstream derivative product |
| `layernorm_fwd_triton` | 1 | 8 | Variance overflow before reciprocal scale |
| `lora_expand_gemv` | 1 | 4 | Half conversion and multiplication |
| `rmsnorm_fused_llama` | 1 | 4 | Mean square before reciprocal scale |
| `rope_embedding` | 1 | 1 | Product rounding in rotation |
| `rope_transform` | 2 | 2 | Forward and backward rotation products |
| `rotary_transform_ops` | 1 | 1 | Product grouping in rotation |
| `streamk_matmul` | 1 | 1 | Subnormal input times infinity |
| `token_attn_llama2` | 1 | 1 | Product before scaling |
| `triton_attention` | 2 | 17 | Division before both Delta reductions |

If accepted, track width-aware casts and intermediate rounding with these
special inputs as regressions. Separate the subnormal policy from accumulator
width. Check signed infinities, NaN class and finite errors independently.

## TF32 — Dot input precision (T in the original report)

**Propose moving T from tolerance to an interpreter input-precision gap.**
Only `C2/chunk_bwd_dqkg` contributes here. Normal `dq`, `dk`, `dg` and
boundary `dq`, `dk` contain 12 finite errors across five tensors. Normal
`dq[189]` was 1.48587036 on the H800 and 1.64209819 in the reference.
The special case on page I is excluded.

All five [dot calls](../../../bench/tritonbench_g/chunk_bwd_dqkg/chunk_bwd_dqkg.py#L74-L90)
take two arguments with no explicit input precision. Replay the two registered
inputs with ascending reductions and FP32 output storage. For the truncation
control, convert both operands of every dot to FP32, including operands
computed earlier, then mask each word with `0xffffe000` before multiplying.
Keep the remaining arithmetic in binary64 to isolate that change. The FP32
controls additionally round dot results and outer arithmetic to FP32.
The nearest control retains ten fraction bits with ties to even.

Across 2,904 output cells, count positions where the replay exceeds
`0.01 + 0.01 * abs(reference)` in absolute difference. Overlap counts the
positions shared with the H800 failure set. Residuals below are the maximum
absolute differences from the H800 over its **12 failing positions only**.

| Replay | Outside gate | Overlap | Max residual |
| --- | ---: | ---: | ---: |
| Binary64, matching all stored reference values | 0 | 0 | 0.156228 |
| FP32 results and outer arithmetic alone | 0 | 0 | 0.156237 |
| Truncate dot inputs alone | 12 | 12 | 0.00000978 |
| Truncate plus FP32 results and outer arithmetic | 12 | 12 | 0.00000787 |
| Nearest plus FP32 results and outer arithmetic | 13 | 7 | 0.196990 |

The positions distinguish input truncation from the two rounding controls.
They cannot establish which hardware instructions ran. If accepted, track
the source and backend choice of dot operand precision separately from
accumulation. Compare default and explicit precision on the same two inputs
before changing any reference. Keep the original gate for both.
