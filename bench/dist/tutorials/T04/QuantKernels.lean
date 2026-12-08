-- Source: ByteDance-Seed/Triton-distributed@7908e4ea9010bb2238f9f05b28c904fd4b71c60a tutorials/04-deepseek-infer-all2all.py:336-408
-- Licence: MIT
-- Changes: transcribed to Lean; _quant_kernel and _dequant_kernel complete, and _quant_kernel_fixed with the row bound of T04:395-396 added to the scale mask at T04:357
import VeriTile.Dist.Frontend.TritonDist.Segments
import VeriTile.Dist.Frontend.TritonExt.Range
import VeriTile.Dist.Frontend.TritonExt.PayloadForms
import VeriTile.Meta.StatementAudit

/-! Typed quotations of T04's FP8 quantizer K8 (`_quant_kernel`, T04:336–372) and
dequantizer K9 (`_dequant_kernel`, T04:375–408), complete, through the opt-in
`PayloadForms` frontend (#1290). The FP8 pointer casts at T04:350 and T04:387
give `out` (K8) and `input` (K9) FP8 cells: offsets through them count FP8
elements, that is bytes. Floating-point values are uninterpreted payloads; no
statement here or in the proofs is about them.

`_quant_kernel_fixed` is K8 with the scale mask of T04:357 replaced by the
row-bounded scale mask that K9 uses at T04:395–396. It is the proof target for
K8's memory safety; it is not pinned source. `check_sources.py` derives all
three bodies from the pinned tutorial. -/
namespace VeriTile.Bench.T04
open VeriTile VeriTile.Triton VeriTile.Dist.Frontend.TritonDist
open VeriTile.Dist.Frontend.TritonExt.Range VeriTile.Dist.Frontend.TritonExt.PayloadForms
open scoped VeriTile.Dist.Frontend.TritonDist

def quantSignature : CallSignature where
  pointers := [("out", .bf16), ("out_scale", .fp32), ("t", .bf16)]
  scalars := [("m", .integer)]
  constexpr := ["N", "FP8_GSIZE", "BM"]

def dequantSignature : CallSignature where
  pointers := [("out", .bf16), ("input", .bf16), ("scales", .fp32)]
  scalars := [("m", .integer)]
  constexpr := ["N", "FP8_GSIZE", "BM"]

/-- K8 `_quant_kernel`, complete (T04:336–372). Its scale mask (T04:357) has no row bound. -/
def _quant_kernel (out out_scale t : RegionName) (N FP8_GSIZE BM : Nat) : ComputeKernel :=
  with_triton_signature quantSignature in triton {
    pid = tl.program_id(0)
    FP8_MAX_INV = tl.constexpr(1 / 448.)
    NUM_GROUPS: tl.constexpr = N // FP8_GSIZE
    UNROLL_FACTOR: tl.constexpr = 4
    off_m = pid * BM + tl.arange(0, BM)
    off_n = tl.arange(0, UNROLL_FACTOR * FP8_GSIZE)
    input_ptrs = t + off_m[:, None] * N + off_n[None, :]
    out_ptrs = tl.cast(out, tl.pointer_type(
        tl.float8e4nv)) + off_m[:, None] * N + off_n[None, :]
    out_scale_ptrs = out_scale + off_m[:, None] * NUM_GROUPS + tl.arange(
        0, UNROLL_FACTOR)[None, :]
    for i in tl.static_range(0, NUM_GROUPS, UNROLL_FACTOR):
        group_mask = off_m[:, None] < m and (off_n[None, :]
                                             < N - i * FP8_GSIZE)
        scale_mask = tl.arange(0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i
        group = tl.reshape(tl.load(input_ptrs, group_mask, 0.),
                           (BM * UNROLL_FACTOR, FP8_GSIZE))
        scale = tl.max(tl.abs(group), 1, keep_dims=True).to(
            tl.float32) * FP8_MAX_INV
        quant = (group.to(tl.float32) / scale).to(tl.float8e4nv)
        tl.store(out_ptrs,
                 tl.reshape(quant, (BM, UNROLL_FACTOR * FP8_GSIZE)),
                 mask=group_mask)
        tl.store(out_scale_ptrs,
                 tl.reshape(scale, (BM, UNROLL_FACTOR)),
                 mask=scale_mask)
        input_ptrs += UNROLL_FACTOR * FP8_GSIZE
        out_ptrs += UNROLL_FACTOR * FP8_GSIZE
        out_scale_ptrs += UNROLL_FACTOR
}

/-- K8 with the row bound added to the scale mask at T04:357, as K9 writes it at T04:395–396. -/
def _quant_kernel_fixed (out out_scale t : RegionName) (N FP8_GSIZE BM : Nat) : ComputeKernel :=
  with_triton_signature quantSignature in triton {
    pid = tl.program_id(0)
    FP8_MAX_INV = tl.constexpr(1 / 448.)
    NUM_GROUPS: tl.constexpr = N // FP8_GSIZE
    UNROLL_FACTOR: tl.constexpr = 4
    off_m = pid * BM + tl.arange(0, BM)
    off_n = tl.arange(0, UNROLL_FACTOR * FP8_GSIZE)
    input_ptrs = t + off_m[:, None] * N + off_n[None, :]
    out_ptrs = tl.cast(out, tl.pointer_type(
        tl.float8e4nv)) + off_m[:, None] * N + off_n[None, :]
    out_scale_ptrs = out_scale + off_m[:, None] * NUM_GROUPS + tl.arange(
        0, UNROLL_FACTOR)[None, :]
    for i in tl.static_range(0, NUM_GROUPS, UNROLL_FACTOR):
        group_mask = off_m[:, None] < m and (off_n[None, :]
                                             < N - i * FP8_GSIZE)
        scale_mask = off_m[:, None] < m and (tl.arange(
            0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i)
        group = tl.reshape(tl.load(input_ptrs, group_mask, 0.),
                           (BM * UNROLL_FACTOR, FP8_GSIZE))
        scale = tl.max(tl.abs(group), 1, keep_dims=True).to(
            tl.float32) * FP8_MAX_INV
        quant = (group.to(tl.float32) / scale).to(tl.float8e4nv)
        tl.store(out_ptrs,
                 tl.reshape(quant, (BM, UNROLL_FACTOR * FP8_GSIZE)),
                 mask=group_mask)
        tl.store(out_scale_ptrs,
                 tl.reshape(scale, (BM, UNROLL_FACTOR)),
                 mask=scale_mask)
        input_ptrs += UNROLL_FACTOR * FP8_GSIZE
        out_ptrs += UNROLL_FACTOR * FP8_GSIZE
        out_scale_ptrs += UNROLL_FACTOR
}

/-- K9 `_dequant_kernel`, complete (T04:375–408). -/
def _dequant_kernel (out input scales : RegionName) (N FP8_GSIZE BM : Nat) : ComputeKernel :=
  with_triton_signature dequantSignature in triton {
    pid = tl.program_id(0)
    NUM_GROUPS: tl.constexpr = N // FP8_GSIZE
    UNROLL_FACTOR: tl.constexpr = 4
    off_m = pid * BM + tl.arange(0, BM)
    off_n = tl.arange(0, UNROLL_FACTOR * FP8_GSIZE)
    input_ptrs = tl.cast(input, tl.pointer_type(
        tl.float8e4nv)) + off_m[:, None] * N + off_n[None, :]
    input_scale_ptrs = scales + off_m[:, None] * NUM_GROUPS + tl.arange(
        0, UNROLL_FACTOR)[None, :]
    out_ptrs = out + off_m[:, None] * N + off_n[None, :]
    for i in tl.static_range(0, NUM_GROUPS, UNROLL_FACTOR):
        group_mask = off_m[:, None] < m and (off_n[None, :]
                                             < N - i * FP8_GSIZE)
        scale_mask = off_m[:, None] < m and (tl.arange(
            0, UNROLL_FACTOR)[None, :] < NUM_GROUPS - i)
        group = tl.reshape(tl.load(input_ptrs, group_mask, 0.),
                           (BM * UNROLL_FACTOR, FP8_GSIZE))
        scale = tl.reshape(tl.load(input_scale_ptrs, scale_mask, 0.),
                           (BM * UNROLL_FACTOR, 1))
        deq = (group.to(tl.float32) * scale).to(tl.bfloat16)
        tl.store(out_ptrs,
                 tl.reshape(deq, (BM, UNROLL_FACTOR * FP8_GSIZE)),
                 mask=group_mask)
        input_ptrs += UNROLL_FACTOR * FP8_GSIZE
        input_scale_ptrs += UNROLL_FACTOR
        out_ptrs += UNROLL_FACTOR * FP8_GSIZE
}

end VeriTile.Bench.T04
