"""Generate B1 launch specs and tensor fixtures from independent CPU formulas.

The matmul fixtures use small integers or dyadic values. Each product and sum
is exact and the FP32 results do not depend on the accumulation order.
FP16 inputs and the FP16 casts inside the LoRA kernels hold such values too, so
an FP16 rounding would not change them. The rotary case uses binary64
transcendentals and rounds only the fixture output to FP32. Rowwise
dequantization rounds the host scalar to FP32 and the result directly to FP16.
"""

import argparse
import json
from pathlib import Path
import math
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
# File-interface launches without a seq-full-001 GPU reference.
EXTRA_TASKS = {
    "dequantize_rowwise",
    "matmul_dequant_int4",
    "matmul_dequantize",
    "matmul_dequantize_int4",
    "matmul_dequantize_s2",
    "matmul_leakyrelu",
    "matmul_leakyrelu_fp8",
    "matmul_persistent_triton",
    "matmul_triton_autotune",
    "triton_matmul",
}
sys.path.insert(0, str(ROOT))
from scripts.interp.tensorfile import Tensor

# BF16 values are given as their 16-bit patterns.
CODES = {"fp32": "f", "fp64": "d", "fp16": "e", "bf16": "H", "int8": "b", "uint8": "B", "int32": "i",
         "int64": "q"}


def case(task, function, declaration, grid, constants, args, inputs, outputs, *, source_task=None):
    """One launch: `args` lists buffer names and (scalar, value) pairs in source order."""
    files = {}

    def files_for(ports, role):
        descriptors = {}
        for port, (dtype, shape, values) in ports.items():
            path = HERE / f"{task}-{role}-{port}.tensor"
            count = 1
            for extent in shape:
                count *= extent
            assert len(values) == count, (task, port)
            payload = struct.pack(f"<{count}{CODES[dtype]}", *values)
            if role == "out" and dtype == "fp16" and struct.unpack(f"<{count}e", payload) != tuple(values):
                raise ValueError(f"{task}.{port} needs rounding and cannot use the exact FP16 route")
            files[path] = Tensor(dtype, tuple(shape), payload).to_bytes()
            descriptors[port] = {"dtype": dtype, "shape": shape, "file": path.relative_to(ROOT).as_posix()}
        return descriptors

    input_desc = files_for(inputs, "in")
    output_desc = files_for(outputs, "out")
    spec = {
        "version": 1,
        "kernel": {
            "name": task,
            "lean": declaration,
            "source": f"bench/tritonbench_g/{source_task or task}/{source_task or task}.py::{function}",
        },
        "grid": grid,
        "launch": {"carrier": "binary64"},
        "constexpr": constants,
        "arguments": [
            {"parameter": arg, "buffer": arg} if isinstance(arg, str)
            else {"parameter": arg[0], "value": arg[1]}
            for arg in args
        ],
        "input_classes": [{
            "class": "boundary",
            "inputs": input_desc,
            "expected": {name: desc["file"] for name, desc in output_desc.items()},
        }],
        "output_buffers": [
            {"name": name, "dtype": desc["dtype"], "shape": desc["shape"]}
            for name, desc in output_desc.items()
        ],
    }
    group = "fixture_specs" if task in EXTRA_TASKS else "specs"
    files[ROOT / f"experiments/interp_gpu/{group}/B1/{task}.json"] = (json.dumps(spec, indent=2) + "\n").encode()
    return files


def grid_values(rows, columns, seed):
    """Deterministic small integers in [-4, 4] with no common pattern across rows."""
    return [[((seed + 3 * r + 5 * c + r * c) % 9) - 4 for c in range(columns)] for r in range(rows)]


def flatten(rows):
    return [value for row in rows for value in row]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


def matmul_triton1():
    m, n, k = 3, 5, 6
    a, b = grid_values(m, k, 1), grid_values(k, n, 2)
    return case("matmul_triton1", "matmul_kernel", "VeriTile.Bench.Repairs.MatmulTriton1.Kernel.bodyKernel",
                [4], {"m_block_size": 2, "k_block_size": 4, "n_block_size": 4},
                ["x_ptr", "y_ptr", "z_ptr", ("m_size", m), ("k_size", k), ("n_size", n),
                 ("stride_xm", k), ("stride_xk", 1), ("stride_yk", n), ("stride_yn", 1),
                 ("stride_zm", n), ("stride_zn", 1)],
                {"x_ptr": ("fp32", [m, k], flatten(a)), "y_ptr": ("fp32", [k, n], flatten(b))},
                {"z_ptr": ("fp32", [m, n], flatten(matmul(a, b)))})


def matmul_triton2():
    m, n, k = 3, 5, 6
    a, b = grid_values(m, k, 3), grid_values(k, n, 4)
    return case("matmul_triton2", "matmul_kernel", "VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.bodyKernel",
                [4], {"BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": 4, "BLOCK_SIZE_K": 4, "GROUP_SIZE_M": 2},
                ["a_ptr", "b_ptr", "c_ptr", ("M", m), ("N", n), ("K", k),
                 ("stride_am", k), ("stride_ak", 1), ("stride_bk", n), ("stride_bn", 1),
                 ("stride_cm", n), ("stride_cn", 1)],
                {"a_ptr": ("fp32", [m, k], flatten(a)), "b_ptr": ("fp32", [k, n], flatten(b))},
                {"c_ptr": ("fp32", [m, n], flatten(matmul(a, b)))})


def gemm(task, function, declaration, grid, constants, names, buffers, m, n, k, seed):
    """Row-major `C = A @ B` with the nine GEMM scalars named in source order."""
    a, b = grid_values(m, k, seed), grid_values(k, n, seed + 1)
    values = {"M": m, "N": n, "K": k, "stride_am": k, "stride_ak": 1, "stride_bk": n, "stride_bn": 1,
              "stride_cm": n, "stride_cn": 1}
    a_port, b_port, c_port = buffers
    args = [port if port in buffers else (port, values[port]) for port in names]
    return case(task, function, declaration, grid, constants, args,
                {a_port: ("fp32", [m, k], flatten(a)), b_port: ("fp32", [k, n], flatten(b))},
                {c_port: ("fp32", [m, n], flatten(matmul(a, b)))})


GEMM_ARGS = ["M", "N", "K", "stride_am", "stride_ak", "stride_bk", "stride_bn", "stride_cm", "stride_cn"]


def matmul_kernel():
    return gemm("matmul_kernel", "matmul_kernel", "VeriTile.Bench.Repairs.MatmulKernel.KernelSource.typedKernel",
                [2, 2], {"BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": 4, "BLOCK_SIZE_K": 4},
                ["c_ptr", "a_ptr", "b_ptr", *GEMM_ARGS], ("a_ptr", "b_ptr", "c_ptr"), 3, 5, 6, 5)


def iv_dependent_matmul():
    return gemm("iv_dependent_matmul", "iv_dependent_matmul_kernel_i64",
                "VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.originalKernel",
                [4], {"BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": 4, "BLOCK_SIZE_K": 4},
                ["a_ptr", "b_ptr", "c_ptr", *GEMM_ARGS], ("a_ptr", "b_ptr", "c_ptr"), 3, 5, 6, 7)


def batched_vecmat_mult():
    dm = dn = dk = 4
    a = grid_values(dm, dk, 7)
    b = [grid_values(dn, dk, 9 + m) for m in range(dm)]
    out = [[sum(a[m][kk] * b[m][n][kk] for kk in range(dk)) for n in range(dn)] for m in range(dm)]
    return case("batched_vecmat_mult", "batched_vecmat_kernel", "VeriTile.Bench.Repairs.BatchedVecmatMult.sourceKernel",
                [2, 2], {"block_m": 2, "block_n": 2, "block_k": 2},
                ["A", "B", ("dim_m", dm), ("dim_n", dn), ("dim_k", dk), "output"],
                {"A": ("fp32", [dm, dk], flatten(a)),
                 "B": ("fp32", [dm, dn, dk], [x for plane in b for row in plane for x in row])},
                {"output": ("fp32", [dm, dn], flatten(out))})


def matrix_vector_multip():
    n, m = 3, 6
    a, b = grid_values(n, m, 8), flatten(grid_values(m, 1, 10))
    return case("matrix_vector_multip", "mv_contiguous_kernel", "VeriTile.Bench.Repairs.MatrixVectorMultip.Kernels.bodyKernel",
                [2], {"BLOCK_N": 2, "BLOCK_M": 4},
                ["A", "B", "C", ("N", n), ("M", m), ("stride_an", m), ("stride_am", 1), ("stride_bm", 1),
                 ("stride_cn", 1)],
                {"A": ("fp32", [n, m], flatten(a)), "B": ("fp32", [m], b)},
                {"C": ("fp32", [n], [sum(a[i][j] * b[j] for j in range(m)) for i in range(n)])})


def bmm_optimized():
    batch, m, n, k = 2, 5, 3, 5
    a = [grid_values(m, k, 11 + i) for i in range(batch)]
    b = [grid_values(k, n, 13 + i) for i in range(batch)]
    out = [matmul(a[i], b[i]) for i in range(batch)]
    return case("bmm_optimized", "bmm_kernel", "VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.Source.sourceKernel",
                [3, 2, 2], {"TILE_M": 2, "TILE_N": 2, "TILE_K": 4, "GROUP_M": 2,
                            "DIVISIBLE_M": 0, "DIVISIBLE_N": 0, "DIVISIBLE_K": 0},
                ["A", "B", "O", ("M", m), ("N", n), ("K", k)],
                {"A": ("fp32", [batch, m, k], [x for t in a for x in flatten(t)]),
                 "B": ("fp32", [batch, k, n], [x for t in b for x in flatten(t)])},
                {"O": ("fp32", [batch, m, n], [x for t in out for x in flatten(t)])})


def int32(word):
    return word - (1 << 32) if word >= 1 << 31 else word


def int4_matmul():
    m, n, k, group = 3, 8, 16, 8
    groups = k // group
    a = grid_values(m, k, 17)
    # Nibble q of packed row r, column c is weight row 8r+q. The top nibbles
    # reach 8..15, so some words are negative as int32.
    nibbles = [[(3 * kk + 5 * c + kk * c) % 16 for c in range(n)] for kk in range(k)]
    packed = [[int32(sum(nibbles[8 * r + q][c] << (4 * q) for q in range(8))) for c in range(n)]
              for r in range(k // 8)]
    zeros = [[(g * 7 + c * 3 + 2) % 16 for c in range(n)] for g in range(groups)]
    packed_zeros = [[int32(sum(zeros[g][8 * w + q] << (4 * q) for q in range(8))) for w in range(n // 8)]
                    for g in range(groups)]
    scales = [[[0.5, 1.0, 2.0, 0.25][(g + c) % 4] for c in range(n)] for g in range(groups)]
    weight = [[(nibbles[kk][c] - zeros[kk // group][c]) * scales[kk // group][c] for c in range(n)]
              for kk in range(k)]
    return case("int4_matmul", "matmul_kernel", "VeriTile.Bench.Repairs.Int4Matmul.KernelSource.sourceKernel",
                [4, 1], {"BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": 4, "BLOCK_SIZE_K": 8, "GROUP_SIZE_M": 2, "SPLIT_K": 1},
                ["a_ptr", "b_ptr", "c_ptr", "bs_ptr", "bzp_ptr", ("M", m), ("N", n), ("K", k),
                 ("stride_am", k), ("stride_ak", 1), ("stride_bk", n), ("stride_bn", 1),
                 ("stride_cm", n), ("stride_cn", 1), ("stride_bsk", n), ("stride_bsn", 1),
                 ("stride_bzpk", n // 8), ("stride_bzpn", 1), ("group_size", group)],
                {"a_ptr": ("fp32", [m, k], flatten(a)), "b_ptr": ("int32", [k // 8, n], flatten(packed)),
                 "bs_ptr": ("fp32", [groups, n], flatten(scales)),
                 "bzp_ptr": ("int32", [groups, n // 8], flatten(packed_zeros))},
                {"c_ptr": ("fp32", [m, n], flatten(matmul(a, weight)))})


# bmm_chunk_*: batch 2, sequence 5 in chunks of 3 (the last one partial), 2 groups, K = 3.
BATCH, SEQ, CHUNK, GROUPS, FEAT = 2, 5, 3, 2, 3
CHUNKS = -(-SEQ // CHUNK)


def sequence_tensor(seed):
    return [[[[((seed + 2 * bb + 3 * t + 5 * h + 7 * f + t * f) % 9) - 4 for f in range(FEAT)]
              for h in range(GROUPS)] for t in range(SEQ)] for bb in range(BATCH)]


def flat4(t):
    return [x for a in t for b in a for c in b for x in c]


def bmm_chunk_fwd():
    a, b = sequence_tensor(1), sequence_tensor(2)
    seq_idx = [[0, 0, 1, 1, 1], [0, 1, 1, 1, 2]]
    out = []
    for bb in range(BATCH):
        for c in range(CHUNKS):
            limit = min(CHUNK, SEQ - c * CHUNK)
            for h in range(GROUPS):
                for i in range(CHUNK):
                    for j in range(CHUNK):
                        if i < limit and j < limit and seq_idx[bb][c * CHUNK + i] == seq_idx[bb][c * CHUNK + j]:
                            ti, tj = c * CHUNK + i, c * CHUNK + j
                            out.append(sum(a[bb][ti][h][f] * b[bb][tj][h][f] for f in range(FEAT)))
                        else:
                            out.append(0)
    strides = {"stride_a_batch": SEQ * GROUPS * FEAT, "stride_a_seqlen": GROUPS * FEAT, "stride_a_head": FEAT,
               "stride_ak": 1}
    args = ["a_ptr", "b_ptr", "out_ptr", "seq_idx_ptr", ("seqlen", SEQ), ("chunk_size", CHUNK), ("K", FEAT),
            ("ngroups", GROUPS), *strides.items(),
            *((name.replace("_a_", "_b_").replace("stride_ak", "stride_bk"), value) for name, value in strides.items()),
            ("stride_out_batch", CHUNKS * GROUPS * CHUNK * CHUNK), ("stride_out_chunk", GROUPS * CHUNK * CHUNK),
            ("stride_out_head", CHUNK * CHUNK), ("stride_outm", CHUNK), ("stride_outn", 1),
            ("stride_seq_idx_batch", SEQ), ("stride_seq_idx_seqlen", 1)]
    return case("bmm_chunk_fwd", "_bmm_chunk_fwd_kernel_repaired", "VeriTile.Bench.Repairs.BmmChunkFwd.originalKernel",
                [4, BATCH, CHUNKS * GROUPS],
                {"IS_CAUSAL": 0, "HAS_SEQ_IDX": 1, "BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": 2, "BLOCK_SIZE_K": 2},
                args,
                {"a_ptr": ("fp32", [BATCH, SEQ, GROUPS, FEAT], flat4(a)),
                 "b_ptr": ("fp32", [BATCH, SEQ, GROUPS, FEAT], flat4(b)),
                 "seq_idx_ptr": ("int64", [BATCH, SEQ], flatten(seq_idx))},
                {"out_ptr": ("fp32", [BATCH, CHUNKS, GROUPS, CHUNK, CHUNK], out)})


def bmm_chunk_bwd():
    a, res = sequence_tensor(3), sequence_tensor(4)
    # dout[b][c][h][x][y]: the kernel contracts x (the chunk position) with a.
    dout = [[[[[((bb + 2 * c + 3 * h + 5 * x + 7 * y + x * y) % 7) - 3 for y in range(CHUNK)] for x in range(CHUNK)]
              for h in range(GROUPS)] for c in range(CHUNKS)] for bb in range(BATCH)]
    db = [[[[0] * FEAT for _ in range(GROUPS)] for _ in range(SEQ)] for _ in range(BATCH)]
    for bb in range(BATCH):
        for c in range(CHUNKS):
            limit = min(CHUNK, SEQ - c * CHUNK)
            for h in range(GROUPS):
                for mm in range(limit):
                    for f in range(FEAT):
                        db[bb][c * CHUNK + mm][h][f] = res[bb][c * CHUNK + mm][h][f] + sum(
                            dout[bb][c][h][cs][mm] * a[bb][c * CHUNK + cs][h][f] for cs in range(limit))
    seq_strides = lambda prefix, last: [(f"stride_{prefix}_batch", SEQ * GROUPS * FEAT),
                                        (f"stride_{prefix}_seqlen", GROUPS * FEAT),
                                        (f"stride_{prefix}_head", FEAT), (last, 1)]
    args = ["a_ptr", "dout_ptr", "db_ptr", "res_ptr", ("seqlen", SEQ), ("chunk_size", CHUNK), ("K", FEAT),
            ("ngroups", GROUPS), *seq_strides("a", "stride_ak"),
            ("stride_dout_batch", CHUNKS * GROUPS * CHUNK * CHUNK), ("stride_dout_chunk", GROUPS * CHUNK * CHUNK),
            ("stride_dout_head", CHUNK * CHUNK), ("stride_dout_csize_m", CHUNK), ("stride_dout_csize_n", 1),
            *seq_strides("db", "stride_db_k"), *seq_strides("res", "stride_res_k")]
    return case("bmm_chunk_bwd", "_bmm_chunk_bwd_kernel", "VeriTile.Bench.Repairs.BmmChunkBwd.Kernels.sourceKernel",
                [4, BATCH, CHUNKS * GROUPS],
                {"HAS_RESIDUAL": 1, "BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": 2, "BLOCK_SIZE_CS": 2},
                args,
                {"a_ptr": ("fp32", [BATCH, SEQ, GROUPS, FEAT], flat4(a)),
                 "dout_ptr": ("fp32", [BATCH, CHUNKS, GROUPS, CHUNK, CHUNK],
                              [x for p in dout for q in p for r in q for row in r for x in row]),
                 "res_ptr": ("fp32", [BATCH, SEQ, GROUPS, FEAT], flat4(res))},
                {"db_ptr": ("fp32", [BATCH, SEQ, GROUPS, FEAT], flat4(db))})


def triton_conv2d_fwd():
    channels, size, outputs, kernel, padding, groups = 4, 3, 4, 2, 1, 2
    out_size = size + 2 * padding - kernel + 1
    per_in, per_out = channels // groups, outputs // groups
    image = [[[((2 * c + 3 * y + 5 * x + c * x) % 9) - 4 for x in range(size)] for y in range(size)]
             for c in range(channels)]
    weight = [[[[((o + 3 * c + 5 * y + 7 * x) % 7) - 3 for x in range(kernel)] for y in range(kernel)]
               for c in range(per_in)] for o in range(outputs)]
    out = []
    for o in range(outputs):
        g = o // per_out
        for y in range(out_size):
            for x in range(out_size):
                total = 0
                for c in range(per_in):
                    for dy in range(kernel):
                        for dx in range(kernel):
                            iy, ix = y - padding + dy, x - padding + dx
                            if 0 <= iy < size and 0 <= ix < size:
                                total += image[g * per_in + c][iy][ix] * weight[o][c][dy][dx]
                out.append(total)
    names = ["batch_dim", "in_feat_dim", "in_height", "in_width", "out_feat_dim", "out_height", "out_width",
             "input_batch_stride", "input_in_feat_stride", "input_height_stride", "input_width_stride",
             "weight_out_feat_stride", "weight_in_feat_stride", "weight_height_stride", "weight_width_stride",
             "output_batch_stride", "output_out_feat_stride", "output_height_stride", "output_width_stride"]
    values = [1, channels, size, size, outputs, out_size, out_size,
              channels * size * size, size * size, size, 1,
              per_in * kernel * kernel, kernel * kernel, kernel, 1,
              outputs * out_size * out_size, out_size * out_size, out_size, 1]
    return case("triton_conv2d_fwd", "conv2d_forward_kernel", "VeriTile.Bench.Repairs.Conv2d.Pasted.originalKernel",
                [2, 2, groups],
                {"kernel_height": kernel, "kernel_width": kernel, "stride_height": 1, "stride_width": 1,
                 "padding_height": padding, "padding_width": padding, "groups": groups, "fp16": 0, "tf32": 0,
                 "BLOCK_SIZE_BATCH_HEIGHT_WIDTH": 8, "BLOCK_SIZE_IN_FEAT": 2, "BLOCK_SIZE_OUT_FEAT": 2},
                ["input_pointer", "weight_pointer", "output_pointer", *zip(names, values)],
                {"input_pointer": ("fp32", [1, channels, size, size], [v for p in image for r in p for v in r]),
                 "weight_pointer": ("fp32", [outputs, per_in, kernel, kernel],
                                    [v for p in weight for q in p for r in q for v in r])},
                {"output_pointer": ("fp32", [1, outputs, out_size, out_size], out)})


def dequantize_matmul():
    k, n = 3, 5
    b = [[-128, 127, -1, 0, 5], [3, -7, 64, -64, 1], [-2, 9, -100, 100, 4]]
    scale = [0.5, -1.25, 2.0, 0.0625, 3.0]
    out = [[b[i][j] * scale[j] for j in range(n)] for i in range(k)]
    return case("dequantize_matmul", "dequantize_kernel",
                "VeriTile.Bench.Repairs.DequantizeMatmul.TypedSource.dequantizeKernel",
                [2, 2], {"BLOCK_SIZE_N": 4, "BLOCK_SIZE_K": 2},
                ["b_ptr", "b_scale_ptr", "fpb_ptr", ("K", k), ("N", n), ("stride_bk", n), ("stride_bn", 1),
                 ("stride_scale", 1), ("stride_fpbk", n), ("stride_fpbn", 1)],
                {"b_ptr": ("int8", [k, n], flatten(b)), "b_scale_ptr": ("fp32", [n], scale)},
                {"fpb_ptr": ("fp32", [k, n], flatten(out))})


def fp4_to_bf16():
    # E2M1 magnitudes by the low three bits; bit 3 is the sign. Each byte unpacks high nibble first.
    magnitudes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    packed = [0x80, 0x12, 0x9F, 0x7E, 0x3B]
    values = []
    for byte in packed:
        for nibble in (byte >> 4, byte & 0xF):
            value = magnitudes[nibble & 7]
            values.append(-value if nibble & 8 else value)
    bits = [struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in values]
    constants = {"sign_mask_f4": 8, "mantissa_mask_f4": 1, "mbits_f4_e2m1": 1, "ebits_f4_e2m1": 2,
                 "f4_e2m1_exp_bias": 1, "mbits_f32": 23, "ebits_f32": 8, "f32_exp_bias": 127,
                 "zero_bits_f32": 0, "zero_point_five_bits_f32": 0x3F000000, "BLOCK_SIZE_IN": 4}
    return case("fp4_to_bf16", "triton_f4_to_bf16_kernel_repaired",
                "VeriTile.Bench.Repairs.Fp4ToBf16.Pasted.originalKernel", [2], constants,
                ["x_ptr", "output_ptr", ("n_elements_in", len(packed))],
                {"x_ptr": ("uint8", [len(packed)], packed)},
                {"output_ptr": ("bf16", [2 * len(packed)], bits)})


def halves(rows, columns, seed):
    return [[v / 2 for v in row] for row in grid_values(rows, columns, seed)]


LORA_INDICES = [1, -1, 0]


def lora_expand(task, function, declaration, columns, slice_offset, seed):
    """`out[b, slice + n] += x[b] . w[index_b, n]` for batches whose index is not -1 (FP16 weights)."""
    batches, adapters, n, k = len(LORA_INDICES), 2, 5, 3
    x = halves(batches, k, seed)
    w = [grid_values(n, k, seed + 1 + a) for a in range(adapters)]
    before = grid_values(batches, columns, seed + 3)
    out = [row[:] for row in before]
    for b, a in enumerate(LORA_INDICES):
        if a != -1:
            for j in range(n):
                out[b][slice_offset + j] += sum(x[b][kk] * w[a][j][kk] for kk in range(k))
    scalars = [("xm_stride", k), ("xk_stride", 1), ("l0_stride", n * k), ("lora_k_stride", k),
               ("lora_n_stride", 1), ("cm_stride", columns), ("cn_stride", 1)]
    if task == "bgmv_expand_slice":
        scalars.append(("slice_offset", slice_offset))
    return case(task, function, declaration, [n, batches],
                {"BLOCK_N": 256, "BLOCK_K": 4, "SPLIT_N": n, "EVEN_K": 0, "ADD_INPUTS": 1, "CAST_TYPE": 1},
                ["input_ptr", "lora_ptr", "out_ptr", ("N", n), ("K", k), "lora_indices", *scalars],
                {"input_ptr": ("fp32", [batches, k], flatten(x)),
                 "lora_ptr": ("fp16", [adapters, n, k], [v for m in w for row in m for v in row]),
                 "out_ptr": ("fp32", [batches, columns], flatten(before)),
                 "lora_indices": ("int64", [batches], LORA_INDICES)},
                {"out_ptr": ("fp32", [batches, columns], flatten(out))})


def bgmv_expand_slice():
    return lora_expand("bgmv_expand_slice", "_bgmv_expand_slice_kernel",
                       "VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.Pasted.originalKernel", 7, 1, 31)


def lora_expand_gemv():
    return lora_expand("lora_expand_gemv", "_bgmv_expand_kernel",
                       "VeriTile.Bench.Repairs.LoraExpandGemv.Pasted.originalKernel", 6, 0, 41)


def bgmv_shrink_kernel():
    """`out[b, n] += scaling * (x[b] . w[index_b, n])`, accumulated with atomic adds (SPLIT_K = 64)."""
    batches, adapters, n, k, scaling = len(LORA_INDICES), 2, 3, 5, 0.5
    x = halves(batches, k, 51)
    w = [grid_values(n, k, 52 + a) for a in range(adapters)]
    before = grid_values(batches, n, 55)
    out = [row[:] for row in before]
    for b, a in enumerate(LORA_INDICES):
        if a != -1:
            for j in range(n):
                out[b][j] += scaling * sum(x[b][kk] * w[a][j][kk] for kk in range(k))
    return case("bgmv_shrink_kernel", "_bgmv_shrink_kernel",
                "VeriTile.Bench.Repairs.BgmvShrinkKernelPhysical.Pasted.originalKernel", [64, batches],
                {"BLOCK_N": 4, "BLOCK_K": 256, "SPLIT_K": 64},
                ["input_ptr", "lora_ptr", "out_ptr", ("N", n), ("K", k), "lora_indices", ("scaling", scaling),
                 ("xm_stride", k), ("xk_stride", 1), ("l0_stride", n * k), ("lora_k_stride", k),
                 ("lora_n_stride", 1), ("cm_stride", n), ("cn_stride", 1)],
                {"input_ptr": ("fp16", [batches, k], flatten(x)),
                 "lora_ptr": ("fp16", [adapters, n, k], [v for m in w for row in m for v in row]),
                 "out_ptr": ("fp32", [batches, n], flatten(before)),
                 "lora_indices": ("int64", [batches], LORA_INDICES)},
                {"out_ptr": ("fp32", [batches, n], flatten(out))})


def sgmv_expand_slice():
    """Segment `batch` of the wrapper loop: `out[start + m, slice + n] += x[start + m] . w[index, n]`."""
    starts, lengths, indices, batch = [0, 2], [2, 3], [1, 0], 1
    tokens, adapters, n, k, columns, slice_offset = 5, 2, 4, 3, 6, 1
    x = halves(tokens, k, 61)
    w = [grid_values(n, k, 62 + a) for a in range(adapters)]
    before = grid_values(tokens, columns, 65)
    out = [row[:] for row in before]
    start, a = starts[batch], indices[batch]
    for m in range(start, start + lengths[batch]):
        for j in range(n):
            out[m][slice_offset + j] += sum(x[m][kk] * w[a][j][kk] for kk in range(k))
    return case("sgmv_expand_slice", "_sgmv_expand_slice_kernel_repaired",
                "VeriTile.Bench.Repairs.SgmvExpandSlice.Pasted.originalKernel", [1],
                {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 16, "EVEN_K": 0, "ADD_INPUTS": 1, "CAST_TYPE": 1},
                ["input_ptr", "lora_ptr", "out_ptr", ("N", n), ("K", k), "b_seq_start_loc", "seq_lens",
                 "lora_indices", ("xm_stride", k), ("xk_stride", 1), ("l0_stride", n * k), ("lora_k_stride", k),
                 ("lora_n_stride", 1), ("cm_stride", columns), ("cn_stride", 1), ("slice_offset", slice_offset),
                 ("batch", batch)],
                {"input_ptr": ("fp32", [tokens, k], flatten(x)),
                 "lora_ptr": ("fp16", [adapters, n, k], [v for m in w for row in m for v in row]),
                 "out_ptr": ("fp32", [tokens, columns], flatten(before)),
                 "b_seq_start_loc": ("int64", [2], starts), "seq_lens": ("int64", [2], lengths),
                 "lora_indices": ("int64", [2], indices)},
                {"out_ptr": ("fp32", [tokens, columns], flatten(out))})


def matmul_tma():
    m = n = k = 4
    a, b = halves(m, k, 71), grid_values(k, n, 72)
    return case("matmul_tma", "matmul_tma_load_store", "VeriTile.Bench.TritonBenchG.MatmulTma.FPValue.typedKernel",
                [1], {"BLOCK_M": 4, "BLOCK_N": 4, "BLOCK_K": 4, "OUTPUT_F16": 0},
                ["a_ptr", "b_ptr", "c_ptr", ("M", m), ("N", n), ("K", k), ("stride_am", k), ("stride_ak", 1),
                 ("stride_bk", n), ("stride_bn", 1), ("stride_cm", n), ("stride_cn", 1)],
                {"a_ptr": ("fp16", [m, k], flatten(a)), "b_ptr": ("fp16", [k, n], flatten(b))},
                {"c_ptr": ("fp32", [m, n], flatten(matmul(a, b)))})


def clear_upper():
    shape = [2, 2, 3, 3]
    data = list(range(1, 37))
    expected = [0 if i % 3 > (i // 3) % 3 else v for i, v in enumerate(data)]
    return case("bmm_chunk_fwd_clear_upper", "_clear_causal_upper",
                "VeriTile.Bench.Repairs.BmmChunkFwd.clearUpperKernel",
                [1, 2, 2], {"BLOCK_M": 32, "BLOCK_N": 64},
                ["Out", ("chunk_size", 3), ("chunk_heads", 2)],
                {"Out": ("fp32", shape, data)}, {"Out": ("fp32", shape, expected)},
                source_task="bmm_chunk_fwd")


def pack(values):
    """Form packed nibbles independently of the kernel's shifts."""
    word = sum(v << (4 * i) for i, v in enumerate(values))
    return word if word < 2**31 else word - 2**32


def unpack_int4():
    files = {}
    for seed, task in enumerate(("matmul_dequant_int4", "matmul_dequantize"), 1):
        w = [[(3 * i + j + seed) % 16 for j in range(8)] for i in range(16)]
        zeros = [[(7 * g + 2 * j + seed) % 16 for j in range(8)] for g in range(2)]
        scales = [[(1 + g + j) / 4 for j in range(8)] for g in range(2)]
        packed = [pack(w[g*8+i][j] for i in range(8)) for g in range(2) for j in range(8)]
        expected = [(w[i][j] - zeros[i//8][j]) * scales[i//8][j]
                    for i in range(16) for j in range(8)]
        files |= case(task + "_unpack", "dequantize_kernel",
                      "VeriTile.Bench.TritonBenchG.MatmulDequantInt4.Body.dequantizeKernel",
                      [1, 1], {"BLOCK_SIZE_K": 64, "BLOCK_SIZE_N": 32},
                      ["b_ptr", "b_scale_ptr", "b_zp_ptr", "fpb_ptr", ("K", 16), ("N", 8),
                       ("group_size", 8), ("stride_bk", 8), ("stride_bn", 1), ("stride_bsk", 8),
                       ("stride_bsn", 1), ("stride_bzpk", 1), ("stride_bzpn", 1),
                       ("stride_fpbk", 8), ("stride_fpbn", 1)],
                      {"b_ptr": ("int32", [2, 8], packed), "b_scale_ptr": ("fp32", [2, 8], flatten(scales)),
                       "b_zp_ptr": ("int32", [2, 1], [pack(z) for z in zeros])},
                      {"fpb_ptr": ("fp32", [16, 8], expected)}, source_task=task)
    return files


def standalone_rbe():
    x = list(range(-7, 8))
    out = []
    for row in range(3):
        for col in range(0, 5, 2):
            angle = (3 + row) / (10000.0 ** (col / 128))
            i = row * 5 + col
            u, v = x[i], x[i+1] if col + 1 < 5 else 0
            out.append(u * math.cos(angle) - v * math.sin(angle))
            if col + 1 < 5:
                out.append(u * math.sin(angle) + v * math.cos(angle))
    return case("rms_rbe_matmul_rotary", "rbe_triton",
                "VeriTile.Bench.Repairs.RmsRbeMatmul.TypedSource.rbeKernel", [1, 4],
                {"THETA": 10000, "BLOCK_SIZE_M": 2, "BLOCK_SIZE_K": 4},
                ["x_ptr", "out_ptr", ("M", 3), ("K", 5), ("stride_x_batch", 15),
                 ("stride_x_m", 5), ("stride_x_n", 1), ("stride_out_batch", 15),
                 ("stride_out_m", 5), ("stride_out_n", 1), ("start_token_position", 3)],
                {"x_ptr": ("fp32", [1, 3, 5], x)}, {"out_ptr": ("fp32", [1, 3, 5], out)},
                source_task="rms_rbe_matmul")


def half_gemms():
    """The optional Leaky ReLU is off. Use positive dot products in those fixtures."""
    files = {}
    configs = [
        ("matmul_leakyrelu", "TritonBenchG.MatmulLeakyrelu.Pasted", "fp16"),
        ("matmul_leakyrelu_fp8", "Repairs.MatmulLeakyreluFp8ScalarCast.Pasted", "fp32"),
        ("matmul_triton_autotune", "TritonBenchG.MatmulTritonAutotune.Pasted", "fp16"),
        ("matmul_persistent_triton", "Repairs.MatmulPersistentTritonScalarCast.TypedSource", "fp16"),
        ("triton_matmul", "TritonBenchG.TritonMatmul.Repair.Source", "fp16"),
    ]
    for seed, (task, namespace, dtype) in enumerate(configs):
        persistent = task == "matmul_persistent_triton"
        leaky = task not in ("triton_matmul", "matmul_persistent_triton")
        function = {"triton_matmul": "matmul_kernel_repaired",
                    "matmul_persistent_triton": "matmul_kernel_persistent"}.get(task, "matmul_kernel")
        declaration = ".rawKernel" if task == "triton_matmul" else ".originalKernel"
        constants = {"BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": 4, "BLOCK_SIZE_K": 4, "GROUP_SIZE_M": 2}
        a, b = grid_values(3, 6, seed), grid_values(6, 5, seed+1)
        if persistent:
            constants["NUM_SMS"] = 2
        if leaky:
            constants["ACTIVATION"] = 0  # The source compares to "leaky_relu". Select the default branch.
            a = [[abs(x) + 1 for x in row] for row in a]
            b = [[abs(x) + 1 for x in row] for row in b]
        c = flatten(matmul(a, b))
        if leaky:
            assert min(c) > 0
        files |= case(task, function, "VeriTile.Bench." + namespace + declaration, [2 if persistent else 4],
                      constants, ["a_ptr", "b_ptr", "c_ptr", *zip(GEMM_ARGS, [3, 5, 6, 6, 1, 5, 1, 5, 1])],
                      {"a_ptr": (dtype, [3, 6], flatten(a)), "b_ptr": (dtype, [6, 5], flatten(b))},
                      {"c_ptr": ("fp16", [3, 5], c)})
    return files


def fused_int4():
    files = {}
    for seed, task in enumerate(("matmul_dequant_int4", "matmul_dequantize_int4", "matmul_dequantize",
                                 "matmul_dequantize_s2"), 1):
        split = task == "matmul_dequantize_s2"
        decl = {"matmul_dequantize": "MatmulDequantize.Body.original_matmul4_kernel",
                "matmul_dequantize_s2": "MatmulDequantize.Body.original_matmul_kernel"}.get(
                    task, "MatmulDequantizeInt4.Source.originalKernel")
        scale, zero = ("bs_ptr", "bzp_ptr") if split else ("scales_ptr", "zeros_ptr")
        extras = (["stride_bsk", "stride_bsn", "stride_bzpk", "stride_bzpn", "group_size"] if split else
                  ["stride_scales_g", "stride_scales_n", "stride_zeros_g", "stride_zeros_n", "groupsize"])
        a = grid_values(3, 16, seed + 2)
        w = [[(3 * i + j + seed) % 16 for j in range(8)] for i in range(16)]
        zeros = [[(7 * g + 2 * j + seed) % 16 for j in range(8)] for g in range(2)]
        scales = [[(1 + g + j) / 8 for j in range(8)] for g in range(2)]
        packed = [pack(w[g*8+i][j] for i in range(8)) for g in range(2) for j in range(8)]
        b = [[(w[i][j] - zeros[i//8][j]) * scales[i//8][j] for j in range(8)] for i in range(16)]
        constants = {"BLOCK_SIZE_M": 2, "BLOCK_SIZE_N": 8, "BLOCK_SIZE_K": 8, "GROUP_SIZE_M": 2}
        constants.update({"SPLIT_K": 1} if split else {"NO_GROUPS": 0})
        files |= case(task, "matmul_kernel" if split else "matmul4_kernel", "VeriTile.Bench.TritonBenchG." + decl,
                      [2, 1] if split else [2], constants,
                      ["a_ptr", "b_ptr", "c_ptr", scale, zero, *zip(GEMM_ARGS, [3,8,16,16,1,8,1,8,1]),
                       *zip(extras, [8,1,1,1,8])],
                      {"a_ptr": ("fp16", [3,16], flatten(a)), "b_ptr": ("int32", [2,8], packed),
                       scale: ("fp16", [2,8], flatten(scales)), zero: ("int32", [2,1], [pack(z) for z in zeros])},
                      {"c_ptr": ("fp16", [3,8], flatten(matmul(a, b)))},
                      source_task="matmul_dequantize" if split else task)
    return files


def dequantize_rowwise():
    """The padded lane is masked on both rows of this 2 × 3 input."""
    def fp32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    x = [-127, 0, 64, 127, -127, 1]
    scales = [2.0, 1 + 3 * 2**-11]
    inv = 1.0 / 127
    values = [scales[i // 3] * v * fp32(inv) for i, v in enumerate(x)]
    # 127 * fp32(inv) = 1 - 2^-28. At index 3 the product lies just below
    # a half-precision midpoint. An FP32 detour lands exactly on the tie.
    direct = struct.pack("<6e", *values)
    if direct[6:8] != b"\x01\x3c" or struct.pack("<e", fp32(values[3])) != b"\x02\x3c":
        raise ValueError("dequantize_rowwise no longer distinguishes direct and double rounding")
    return case("dequantize_rowwise", "_dequantize_rowwise_repaired",
                "VeriTile.Bench.Repairs.DequantizeRowwise.bodyKernel", [2],
                {"BLOCK_SIZE": 3, "P2": 4},
                ["x_ptr", "state_x", "output_ptr", ("inv_127", inv), ("n_elements", len(x))],
                {"x_ptr": ("int8", [2, 3], x), "state_x": ("fp32", [2], scales)},
                {"output_ptr": ("fp16", [2, 3], struct.unpack("<6e", direct))})


TASKS = [dequantize_rowwise, half_gemms, fused_int4, standalone_rbe, unpack_int4, clear_upper, matmul_triton1, matmul_triton2, matmul_kernel, iv_dependent_matmul,
         batched_vecmat_mult, matrix_vector_multip,
         bmm_optimized, int4_matmul, bmm_chunk_fwd, bmm_chunk_bwd, triton_conv2d_fwd,
         dequantize_matmul, fp4_to_bf16, bgmv_expand_slice, bgmv_shrink_kernel, lora_expand_gemv,
         sgmv_expand_slice, matmul_tma]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    fixtures = {}
    for task in TASKS:
        fixtures |= task()
    for path, expected in fixtures.items():
        if check:
            if not path.is_file() or path.read_bytes() != expected:
                parser.exit(1, f"stale fixture: {path.relative_to(ROOT)}\n")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(expected)


if __name__ == "__main__":
    main()
