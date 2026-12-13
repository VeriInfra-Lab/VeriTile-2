"""Generate C2 launch specs and tensor fixtures from independent CPU formulas.

Expected outputs are computed here from the Python sources' arithmetic, not by the
runner. A `binary64` launch computes in binary64 and rounds each stored value to FP32;
a `source-rounded` launch rounds every FP32 operation (`Arith.op`).
"""

import argparse
import ctypes
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SPECS = ROOT / "experiments/interp_gpu/specs/C2"
sys.path.insert(0, str(ROOT))
from scripts.interp.tensorfile import Tensor

# The C functions Lean's Float.exp2/log2 call; Python 3.10 has no math.exp2.
_libm = ctypes.CDLL("libm.so.6")
_libm.exp2.restype = _libm.log2.restype = ctypes.c_double
_libm.exp2.argtypes = _libm.log2.argtypes = [ctypes.c_double]
exp2, log2 = _libm.exp2, _libm.log2


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


class Arith:
    """FP32 operations of one carrier. Single +, -, * and / of FP32 values computed in
    binary64 and rounded once are correctly rounded FP32 results."""

    def __init__(self, carrier):
        self.carrier = carrier
        self.round = f32 if carrier == "source-rounded" else (lambda value: value)

    def op(self, value):
        return self.round(value)


def values(count, seed, scale=1.0):
    """Deterministic FP32 inputs with full 24-bit significands, so that FP32 and
    binary64 arithmetic round differently."""
    state = seed
    out = []
    for _ in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        out.append(f32(scale * ((state >> 40) / 2**24 * 4 - 2)))
    return out


def tensor(dtype, shape, data):
    code = {"fp32": "f", "fp64": "d", "int32": "i", "int64": "q"}[dtype]
    return Tensor(dtype, tuple(shape), struct.pack(f"<{len(data)}{code}", *data)).to_bytes()


def case(task, function, declaration, grid, constants, args, inputs, outputs, carrier,
         name=None, classes=()):
    """One spec. `inputs` and `outputs` map a port to (dtype, shape, values) for the
    `boundary` input class; an in-place port appears in both. `classes` adds further
    (class, inputs, outputs) input classes. A `name` other than the task registers a
    schedule of the task under `SPECS/schedules/<name>.json`."""
    files = {}
    name = name or task

    def files_for(prefix, ports, role):
        descriptors = {}
        for port, (dtype, shape, data) in ports.items():
            path = HERE / f"{prefix}-{role}-{port}.tensor"
            files[path] = tensor(dtype, shape, data)
            descriptors[port] = {"dtype": dtype, "shape": shape,
                                 "file": path.relative_to(ROOT).as_posix()}
        return descriptors

    input_classes = []
    for cls, ins, outs in [("boundary", inputs, outputs), *classes]:
        prefix = name if cls == "boundary" else f"{name}-{cls}"
        output_desc = files_for(prefix, outs, "out")
        input_classes.append({
            "class": cls,
            "inputs": files_for(prefix, ins, "in"),
            "expected": {port: desc["file"] for port, desc in output_desc.items()},
        })
    spec = {
        "version": 1,
        "kernel": {
            "name": name,
            "lean": declaration,
            "source": f"bench/tritonbench_g/{task}/{task}.py::{function}",
        },
        "grid": grid,
        "launch": {"carrier": carrier},
        "constexpr": constants,
        "arguments": [
            {"parameter": arg, "buffer": arg} if isinstance(arg, str)
            else {"parameter": arg[0], "value": arg[1]}
            for arg in args
        ],
        "input_classes": input_classes,
        "output_buffers": [
            {"name": port, "dtype": desc[0], "shape": desc[1]}
            for port, desc in outputs.items()
        ],
    }
    path = SPECS / f"{task}.json" if name == task else SPECS / "schedules" / f"{name}.json"
    files[path] = (json.dumps(spec, indent=2) + "\n").encode()
    return files


def chunk_bwd_dqkg():
    """`chunk_simple_gla_bwd_kernel_dqkg` (originalKernel), the wrapper's FP32 launch:
    BT = 64, BK = BV = 16, grid (NK, NT, B * H) = (1, 2, 2); T = 66 leaves a 2-row tail chunk.
    binary64 carrier (tl.dot, tl.exp): binary64 in source order, one FP32 rounding per store;
    `x += tl.dot(a, b)` adds the fresh lane-ordered dot result."""
    carrier = "binary64"
    B, H, T, K, V = 1, 2, 66, 5, 5
    BT, BK, BV = 64, 16, 16
    NT, NK, BH = (T + BT - 1) // BT, (K + BK - 1) // BK, B * H
    scale = 0.4375  # an FP32 value whose JSON decimal is exact (the spec carries it as a number)
    q = values(BH * T * K, 21)
    k = values(BH * T * K, 22)
    v = values(BH * T * V, 23)
    h = values(BH * NT * K * V, 24)
    g = values(BH * T, 25, 0.5)
    do = values(BH * T * V, 26)
    dh = values(BH * NT * K * V, 27)
    dq, dk, dg = [0.0] * (BH * T * K), [0.0] * (BH * T * K), [0.0] * (NK * BH * T)
    exp = math.exp

    def at(buf, base, rows, cols, rs, cs, r, c, nr, nc):
        # make_block_ptr load with boundary_check and zero padding
        return buf[base + r * rs + c * cs] if r < nr and c < nc else 0.0

    for i_bh in range(BH):
        for i_t in range(NT):
            i_k = 0
            t0 = i_t * BT
            bg = [g[i_bh * T + t0 + i] if t0 + i < T else 0.0 for i in range(BT)]
            g_last = g[i_bh * T + min(t0 + BT, T) - 1]
            b_dq = [[0.0] * BK for _ in range(BT)]
            b_dk = [[0.0] * BK for _ in range(BT)]
            b_ds = [[0.0] * BT for _ in range(BT)]
            dg_last = 0.0
            for i_v in range((V + BV - 1) // BV):
                bv = [[at(v, i_bh * T * V, T, V, V, 1, t0 + i, i_v * BV + c, T, V)
                       for c in range(BV)] for i in range(BT)]
                bdo = [[at(do, i_bh * T * V, T, V, V, 1, t0 + i, i_v * BV + c, T, V)
                        for c in range(BV)] for i in range(BT)]
                hb = i_bh * NT * K * V + i_t * K * V
                bh = [[at(h, hb, V, K, 1, V, i_v * BV + r, i_k * BK + c, V, K)
                       for c in range(BK)] for r in range(BV)]
                bdh = [[at(dh, hb, V, K, 1, V, i_v * BV + r, i_k * BK + c, V, K)
                        for c in range(BK)] for r in range(BV)]
                total = 0.0
                for r in range(BV):
                    for c in range(BK):
                        total += bh[r][c] * bdh[r][c]
                dg_last += total
                for i in range(BT):
                    for j in range(BT):
                        acc = 0.0
                        for c in range(BV):
                            acc += bdo[i][c] * bv[j][c]
                        b_ds[i][j] += acc
                    for c in range(BK):
                        acc = 0.0
                        for r in range(BV):
                            acc += bdo[i][r] * bh[r][c]
                        b_dq[i][c] += acc
                        acc = 0.0
                        for r in range(BV):
                            acc += bv[i][r] * bdh[r][c]
                        b_dk[i][c] += acc
            bq = [[at(q, i_bh * T * K, T, K, K, 1, t0 + i, i_k * BK + c, T, K)
                   for c in range(BK)] for i in range(BT)]
            bk = [[at(k, i_bh * T * K, T, K, K, 1, t0 + i, i_k * BK + c, T, K)
                   for c in range(BK)] for i in range(BT)]
            dg_last *= exp(g_last)
            b_dq = [[b_dq[i][c] * exp(bg[i]) * scale for c in range(BK)] for i in range(BT)]
            b_dk = [[b_dk[i][c] * exp(-bg[i] + g_last) for c in range(BK)] for i in range(BT)]
            total = 0.0
            for i in range(BT):
                for c in range(BK):
                    total += b_dk[i][c] * bk[i][c]
            dg_last += total
            b_ds = [[b_ds[i][j] * scale * exp(bg[i] - bg[j]) if i >= j else 0.0
                     for j in range(BT)] for i in range(BT)]
            new_dq = [[0.0] * BK for _ in range(BT)]
            new_dk = [[0.0] * BK for _ in range(BT)]
            for i in range(BT):
                for c in range(BK):
                    acc = 0.0
                    for j in range(BT):
                        acc += b_ds[i][j] * bk[j][c]
                    new_dq[i][c] = b_dq[i][c] + acc
                    acc = 0.0
                    for j in range(BT):
                        acc += b_ds[j][i] * bq[j][c]
                    new_dk[i][c] = b_dk[i][c] + acc
            b_dq, b_dk = new_dq, new_dk
            rows = min(BT, T - t0)
            for i in range(BT):
                acc = 0.0
                for c in range(BK):
                    acc += bq[i][c] * b_dq[i][c] - bk[i][c] * b_dk[i][c]
                b_dg = 0.0 + acc
                if not i < rows - 1:
                    b_dg = b_dg + dg_last
                if t0 + i < T:
                    dg[(i_k * BH + i_bh) * T + t0 + i] = b_dg
                    for c in range(K):
                        dq[i_bh * T * K + (t0 + i) * K + c] = b_dq[i][c]
                        dk[i_bh * T * K + (t0 + i) * K + c] = b_dk[i][c]
    f = lambda xs: [f32(x) for x in xs]
    return case(
        "chunk_bwd_dqkg", "chunk_simple_gla_bwd_kernel_dqkg",
        "VeriTile.Bench.Repairs.ChunkBwdDqkg.TypedSource.originalKernel",
        [NK, NT, BH],
        {"T": T, "K": K, "V": V, "BT": BT, "BK": BK, "BV": BV, "NT": NT},
        ["q", "k", "v", "h", "g", "do", "dh", "dq", "dk", "dg",
         ["s_k_h", T * K], ["s_k_t", K], ["s_v_h", T * V], ["s_v_t", V],
         ["s_h_h", NT * K * V], ["s_h_t", V], ["scale", scale]],
        {"q": ("fp32", [B, H, T, K], q), "k": ("fp32", [B, H, T, K], k),
         "v": ("fp32", [B, H, T, V], v), "h": ("fp32", [B, H, NT * K, V], h),
         "g": ("fp32", [B, H, T], g), "do": ("fp32", [B, H, T, V], do),
         "dh": ("fp32", [B, H, NT * K, V], dh)},
        {"dq": ("fp32", [B, H, T, K], f(dq)), "dk": ("fp32", [B, H, T, K], f(dk)),
         "dg": ("fp32", [NK, B, H, T], f(dg))},
        carrier)


def chunk_delta_fwd():
    """`chunk_delta_rule_fwd_kernel_h` (host `chunk_fwd_h_fn_static_dot` with caller BT = 16:
    BK = next_pow2(K) = 16, BV = 64 since BK <= 64, BC = min(BT, BV) = 16): grid (1, NV, B * H).
    T = 20 gives two chunks (the second a 4-row tail), K = V = 9 mask the 16- and 64-wide blocks.
    Kept this small because the interpreter's registers are unmaterialized functions, so each
    chunk multiplies the evaluation cost of the state by BC * BK (shortcut: one BC sub-chunk
    per chunk and NV = 1; widen once registers are materialized). Host call `(k, u, w, ...)`
    binds the kernel's v to u and d to w. The Lean mirror names its regions
    key/value/weight/corrected/history/initial/final, so the spec's buffers carry those names."""
    carrier = "binary64"
    B, H, T, K, V = 1, 2, 20, 9, 9
    BT, BK, BV = 16, 16, 64
    BC = min(BT, BV)
    NT, NV = -(-T // BT), -(-V // BV)
    k = values(B * H * T * K, 41)
    u = values(B * H * T * V, 42)
    w = values(B * H * T * K, 43)
    h0 = values(B * H * K * V, 44)
    v_new = [0.0] * (B * H * T * V)
    h = [0.0] * (B * H * NT * K * V)
    ht = [0.0] * (B * H * K * V)
    for i_bh in range(B * H):
        for i_v in range(NV):
            cols = [i_v * BV + c for c in range(BV)]
            b_h = [[h0[i_bh * K * V + r * V + c] if r < K and c < V else 0.0 for c in cols]
                   for r in range(BK)]
            for i_t in range(NT):
                for r in range(K):
                    for b, c in enumerate(cols):
                        if c < V:
                            h[i_bh * NT * K * V + i_t * K * V + r * V + c] = f32(b_h[r][b])
                cum = [[0.0] * BV for _ in range(BK)]
                for i_c in range(-(-BT // BC)):
                    ts = [i_t * BT + i_c * BC + j for j in range(BC)]
                    b_k = [[k[i_bh * T * K + t * K + r] if r < K and t < T else 0.0 for t in ts]
                           for r in range(BK)]
                    b_d = [[w[i_bh * T * K + t * K + r] if t < T and r < K else 0.0
                            for r in range(BK)] for t in ts]
                    b_v = [[u[i_bh * T * V + t * V + c] if t < T and c < V else 0.0 for c in cols]
                           for t in ts]
                    for j in range(BC):
                        for b in range(BV):
                            acc = 0.0
                            for r in range(BK):
                                acc = acc + b_d[j][r] * b_h[r][b]
                            b_v[j][b] = b_v[j][b] - acc
                    for j, t in enumerate(ts):
                        for b, c in enumerate(cols):
                            if t < T and c < V:
                                v_new[i_bh * T * V + t * V + c] = f32(b_v[j][b])
                    for r in range(BK):
                        for b in range(BV):
                            acc = 0.0
                            for j in range(BC):
                                acc = acc + b_k[r][j] * b_v[j][b]
                            cum[r][b] = cum[r][b] + acc
                b_h = [[b_h[r][b] + cum[r][b] for b in range(BV)] for r in range(BK)]
            for r in range(K):
                for b, c in enumerate(cols):
                    if c < V:
                        ht[i_bh * K * V + r * V + c] = f32(b_h[r][b])
    files = case(
        "chunk_delta_fwd", "chunk_delta_rule_fwd_kernel_h",
        "VeriTile.Bench.Repairs.ChunkDeltaFwd.sourceKernel",
        [1, NV, B * H],
        {"H": H, "T": T, "K": K, "V": V, "BT": BT, "BC": BC, "BK": BK, "BV": BV, "NT": NT,
         "USE_INITIAL_STATE": 1, "STORE_FINAL_STATE": 1},
        ["key", "value", "weight", "corrected", "history", "initial", "final",
         ["s_qk_h", T * K], ["s_qk_t", K], ["s_qk_d", 1], ["s_w_b", H * T * K],
         ["s_w_h", T * K], ["s_w_t", K], ["s_w_d", 1], ["s_vo_h", T * V], ["s_vo_t", V],
         ["s_vo_d", 1], ["s_h_h", NT * K * V], ["s_h_t", V]],
        {"key": ("fp32", [B, H, T, K], k), "value": ("fp32", [B, H, T, V], u),
         "weight": ("fp32", [B, H, T, K], w), "initial": ("fp32", [B, H, K, V], h0)},
        {"corrected": ("fp32", [B, H, T, V], v_new), "history": ("fp32", [B, H, NT * K, V], h),
         "final": ("fp32", [B, H, K, V], ht)},
        carrier)
    spec_path = SPECS / "chunk_delta_fwd.json"
    spec = json.loads(files[spec_path])
    for arg, parameter in zip(spec["arguments"],
                              ["k", "v", "d", "v_new", "h", "initial_state", "final_state"]):
        arg["parameter"] = parameter
    files[spec_path] = (json.dumps(spec, indent=2) + "\n").encode()
    return files


def chunk_gate_recurrence():
    """`_fwd_recurrence` (forwardKernel) with a `last_kv` seed: BLOCK_MODEL_K = 64,
    BLOCK_MODEL_V = 16, grid (B * H, K // 64, V // 16) = (2, 2, 2), NUM_BLOCK = 3 (two loop
    iterations); seed strides are the dense `last_kv.stride()`."""
    carrier = "binary64"  # fixedEntry: outside the source-rounded fragment
    a = Arith(carrier)
    B, H, N, K, V = 1, 2, 3, 128, 32
    plane = K * V
    s = values(B * H * N * plane, 31)
    d = values(B * H * N, 32)
    seed = values(B * H * plane, 33)
    out = [0.0] * len(s)
    for bh in range(B * H):
        for e in range(plane):
            acc = seed[bh * plane + e]
            out[bh * N * plane + e] = acc
            for i in range(N - 1):
                acc = a.op(a.op(acc * d[bh * N + i]) + s[(bh * N + i) * plane + e])
                out[(bh * N + i + 1) * plane + e] = acc
    out = [f32(x) for x in out]
    return case(
        "chunk_gate_recurrence", "_fwd_recurrence",
        "VeriTile.Bench.Repairs.ChunkGateRecurrence.Kernels.forwardKernel",
        [B * H, K // 64, V // 16],
        {"D_MODEL_K": K, "D_MODEL_V": V, "BLOCK_MODEL_K": 64, "BLOCK_MODEL_V": 16,
         "SEED_B": H * plane, "SEED_H": plane, "SEED_K": V, "SEED_V": 1},
        ["S", "d", "O", ["NUM_HEAD", H], ["NUM_BLOCK", N], "last_kv"],
        {"S": ("fp32", [B, H, N, K, V], s), "d": ("fp32", [B, H, N], d),
         "last_kv": ("fp32", [B, H, K, V], seed)},
        {"O": ("fp32", [B, H, N, K, V], out)},
        carrier)


def chunk_gated_attention():
    """`chunk_gated_abc_fwd_kernel_cum` (cumKernel) as `fwd_pre_repaired` launches it for
    g [1, 2, 20, 40], BT = 16: the zero-padded g_org [1, 2, PT = 32, PS = 64], the first
    autotune configuration BS = 16, PROGRAM_BASE = 0, grid (B * H * NT * PS // BS,) = (16,).
    binary64 carrier (tl.dot): each output is the lane-ordered dot of the lower-triangular
    0/1 mask row with the chunk column, rounded to FP32 once."""
    carrier = "binary64"
    B, H, T, S, BT, BS = 1, 2, 20, 40, 16, 16
    NT = (T + BT - 1) // BT
    PT, PS = NT * BT, (S + 63) // 64 * 64
    logical = values(B * H * T * S, 41)
    g = [logical[(bh * T + t) * S + c] if t < T and c < S else 0.0
         for bh in range(B * H) for t in range(PT) for c in range(PS)]
    out = [0.0] * len(g)
    for bh in range(B * H):
        for i_t in range(NT):
            for i in range(BT):
                for c in range(PS):
                    acc = 0.0
                    for j in range(BT):
                        acc += (1.0 if i >= j else 0.0) * g[(bh * PT + i_t * BT + j) * PS + c]
                    out[(bh * PT + i_t * BT + i) * PS + c] = acc
    out = [f32(x) for x in out]
    return case(
        "chunk_gated_attention", "chunk_gated_abc_fwd_kernel_cum",
        "VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource.cumKernel",
        [B * H * NT * (PS // BS)],
        {"T": PT, "S": PS, "BT": BT, "BS": BS, "BH": B * H, "PROGRAM_BASE": 0},
        ["s", "o", ["s_s_h", PT * PS], ["s_s_t", PS], ["s_s_d", 1]],
        {"s": ("fp32", [B, H, PT, PS], g)},
        {"o": ("fp32", [B, H, PT, PS], out)},
        carrier)


def chunk_gla_fwd():
    """`chunk_gla_fwd_A_kernel_intra_sub_inter` (interOriginalKernel), the first launch of
    `chunk_fwd_intra_gated_gk_fn` for B, H, T, K = 1, 2, 50, 65 and BT = 32: BC = 16, NC = 2,
    BK = 64 (two key-loop iterations, the second masked), grid (NT, NC * NC, B * H) = (2, 4, 2);
    the second chunk's lower sub-block has 2 valid rows. `A` is the wrapper's zero-filled
    buffer (in place). binary64 carrier (tl.dot, tl.exp): `b_A += tl.dot` adds the fresh
    lane-ordered dot."""
    carrier = "binary64"
    B, H, T, K, BT = 1, 2, 50, 65, 32
    BC = 16
    NC, NT, BK, BH = (BT + BC - 1) // BC, (T + BT - 1) // BT, min(64, 1 << (max(16, K) - 1).bit_length()), B * H
    scale = 0.4375  # an FP32 value whose JSON decimal is exact (the spec carries it as a number)
    q = values(BH * T * K, 61)
    k = values(BH * T * K, 62)
    g = values(BH * T * K, 63, 0.5)
    A = [0.0] * (BH * T * BT)
    exp = math.exp

    def tile(buf, bh, r, c):
        return buf[bh * T * K + r * K + c] if r < T and c < K else 0.0

    for bh in range(BH):
        for i_t in range(NT):
            for i_c in range(NC * NC):
                i_i, i_j = i_c // NC, i_c % NC
                if i_t * BT + i_i * BC >= T or i_i <= i_j:
                    continue
                r0, c0 = i_t * BT + i_i * BC, i_t * BT + i_j * BC
                b_A = [[0.0] * BC for _ in range(BC)]
                for i_k in range((K + BK - 1) // BK):
                    o_k = [i_k * BK + x for x in range(BK)]
                    gn = [g[bh * T * K + r0 * K + c] if c < K else 0.0 for c in o_k]
                    qg = [[tile(q, bh, r0 + a, c) * exp(tile(g, bh, r0 + a, c) - gn[x]) * scale
                           for x, c in enumerate(o_k)] for a in range(BC)]
                    kg = [[tile(k, bh, c0 + b, c) * exp(gn[x] - tile(g, bh, c0 + b, c))
                           for b in range(BC)] for x, c in enumerate(o_k)]
                    for a in range(BC):
                        for b in range(BC):
                            acc = 0.0
                            for x in range(BK):
                                acc += qg[a][x] * kg[x][b]
                            b_A[a][b] += acc
                for a in range(BC):
                    if r0 + a < T:
                        for b in range(BC):
                            A[bh * T * BT + (r0 + a) * BT + i_j * BC + b] = b_A[a][b]
    A = [f32(x) for x in A]
    return case(
        "chunk_gla_fwd", "chunk_gla_fwd_A_kernel_intra_sub_inter",
        "VeriTile.Bench.Repairs.ChunkGlaFwd.interOriginalKernel",
        [NT, NC * NC, BH],
        {"T": T, "K": K, "BT": BT, "BC": BC, "BK": BK, "NC": NC},
        ["q", "k", "g", "A", ["s_k_h", T * K], ["s_k_t", K], ["scale", scale]],
        {"q": ("fp32", [B, H, T, K], q), "k": ("fp32", [B, H, T, K], k),
         "g": ("fp32", [B, H, T, K], g), "A": ("fp32", [B, H, T, BT], [0.0] * (BH * T * BT))},
        {"A": ("fp32", [B, H, T, BT], A)},
        carrier)


def chunk_gla_simple():
    """`chunk_simple_gla_fwd_kernel_o_repaired` (originalKernel) as `chunk_fwd_o_fn_repaired`
    launches it for B, H, T, K, V = 1, 2, 20, 65, 5 and BT = 16: BK = 64 (two key-loop
    iterations, the second masked), BV = 8, grid (NV, NT, B * H) = (1, 2, 2).
    binary64 carrier (tl.dot, tl.exp): `x += tl.dot(a, b)` adds the fresh lane-ordered dot."""
    carrier = "binary64"
    B, H, T, K, V, BT = 1, 2, 20, 65, 5, 16
    BK, BV = 64, 8
    NT, NV, NK, BH = (T + BT - 1) // BT, (V + BV - 1) // BV, (K + BK - 1) // BK, B * H
    scale = 0.4375  # an FP32 value whose JSON decimal is exact (the spec carries it as a number)
    q = values(BH * T * K, 51)
    k = values(BH * T * K, 52)
    v = values(BH * T * V, 53)
    h = values(BH * NT * K * V, 54)
    g = values(BH * T, 55, 0.5)
    o = [0.0] * (BH * T * V)
    exp = math.exp

    def dot(a, b, n, m, inner):
        return [[sum_lanes(a[i][x] * b[x][j] for x in range(inner)) for j in range(m)]
                for i in range(n)]

    def sum_lanes(terms):
        acc = 0.0
        for t in terms:
            acc += t
        return acc

    for bh in range(BH):
        for i_t in range(NT):
            for i_v in range(NV):
                rows = [i_t * BT + i for i in range(BT)]
                cols = [i_v * BV + c for c in range(BV)]
                b_o = [[0.0] * BV for _ in range(BT)]
                b_s = [[0.0] * BT for _ in range(BT)]
                for i_k in range(NK):
                    keys = [i_k * BK + x for x in range(BK)]
                    bq = [[q[bh * T * K + r * K + c] if r < T and c < K else 0.0 for c in keys]
                          for r in rows]
                    bk = [[k[bh * T * K + r * K + c] if c < K and r < T else 0.0 for r in rows]
                          for c in keys]
                    bh_ = [[h[bh * NT * K * V + i_t * K * V + c * V + col] if c < K and col < V
                            else 0.0 for col in cols] for c in keys]
                    do = dot(bq, bh_, BT, BV, BK)
                    ds = dot(bq, bk, BT, BT, BK)
                    b_o = [[b_o[i][j] + do[i][j] for j in range(BV)] for i in range(BT)]
                    b_s = [[b_s[i][j] + ds[i][j] for j in range(BT)] for i in range(BT)]
                bg = [g[bh * T + r] if r < T else 0.0 for r in rows]
                b_o = [[b_o[i][j] * exp(bg[i]) for j in range(BV)] for i in range(BT)]
                b_s = [[b_s[i][j] * exp(bg[i] - bg[j]) if i >= j else 0.0 for j in range(BT)]
                       for i in range(BT)]
                bv = [[v[bh * T * V + r * V + col] if r < T and col < V else 0.0 for col in cols]
                      for r in rows]
                sv = dot(b_s, bv, BT, BV, BT)
                for i, r in enumerate(rows):
                    for j, col in enumerate(cols):
                        if r < T and col < V:
                            o[bh * T * V + r * V + col] = (b_o[i][j] + sv[i][j]) * scale
    o = [f32(x) for x in o]
    return case(
        "chunk_gla_simple", "chunk_simple_gla_fwd_kernel_o_repaired",
        "VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.originalKernel",
        [NV, NT, BH],
        {"T": T, "K": K, "V": V, "BT": BT, "BK": BK, "BV": BV},
        ["q", "k", "v", "h", "g", "o", ["s_k_h", T * K], ["s_k_t", K], ["s_v_h", T * V],
         ["s_v_t", V], ["s_h_h", NT * K * V], ["s_h_t", V], ["scale", scale]],
        {"q": ("fp32", [B, H, T, K], q), "k": ("fp32", [B, H, T, K], k),
         "v": ("fp32", [B, H, T, V], v), "h": ("fp32", [B, H, NT * K, V], h),
         "g": ("fp32", [B, H, T], g)},
        {"o": ("fp32", [B, H, T, V], o)},
        carrier)


def gla_secondaries():
    """Two complete diagonal blocks per head. Split writes two partials per score.
    Each later launch consumes the FP32 values actually stored by its predecessor.
    """
    q, k, g = (values(32, seed, 0.25) for seed in range(3))
    h, v = values(32, 3), values(16, 4)
    shape, tile = [1, 2, 4, 4], [1, 2, 4, 2]

    def scores(features):
        result = []
        for i in range(8):
            for col in range(2):
                j = i - i % 2 + col
                result.append(0.0 if i < j else f32(0.5 * sum(
                    q[i * 4 + d] * k[j * 4 + d] * math.exp(g[i * 4 + d] - g[j * 4 + d])
                    for d in features)))
        return result

    parts = scores(range(2)) + scores(range(2, 4))
    merged = [f32(x + y) for x, y in zip(parts[:16], parts[16:])]
    out = []
    for i in range(8):
        for e in range(2):
            carry = sum(0.5 * q[i * 4 + d] * math.exp(g[i * 4 + d]) * h[(i // 2 * 4 + d) * 2 + e]
                        for d in range(4))
            out.append(carry + sum(merged[i * 2 + j] * v[i // 2 * 4 + 2 * j + e]
                                   for j in range(i % 2 + 1)))

    def launch(stage, grid, constants, args, ins, outs):
        fn = "chunk_gla_fwd_A_kernel_intra_sub_intra"
        if stage == "output":
            fn = "chunk_gla_fwd_kernel_o"
        elif stage != "intra":
            fn += "_" + stage
        return case("chunk_gla_fwd", fn, "VeriTile.Bench.Repairs.ChunkGlaFwd." + stage + "OriginalKernel",
                    grid, constants, args, ins, outs, "binary64", name="chunk_gla_fwd_" + stage)

    args = ["q", "k", "g", "A", ("s_k_h", 16), ("s_k_t", 4), ("scale", 0.5)]
    ins = {p: ("fp32", shape, x) for p, x in zip(("q", "k", "g"), (q, k, g))}
    split = {"A": ("fp32", [2, 1, 2, 4, 2], parts)}
    files = launch("intra", [2, 1, 2], dict(T=4, K=4, BT=2, BC=2, BK=4), args, ins,
                   {"A": ("fp32", tile, scores(range(4)))})
    files |= launch("split", [2, 2, 2], dict(T=4, K=4, BT=2, BC=2, BK=2, NC=1), args, ins, split)
    files |= launch("merge", [2, 1, 2], dict(T=4, BT=2, BC=2, NK=2), ["A", "A2"], split,
                    {"A2": ("fp32", tile, merged)})
    strides = dict(s_k_h=16, s_k_t=4, s_v_h=8, s_v_t=2, s_h_h=16, s_h_t=2, scale=0.5)
    files |= launch("output", [1, 2, 2], dict(T=4, K=4, V=2, BT=2, BK=2, BV=2),
                    ["q", "v", "g", "h", "o", "A", *strides.items()],
                    dict(q=ins["q"], v=("fp32", tile, v), g=ins["g"], h=("fp32", [1, 2, 8, 2], h),
                         A=("fp32", tile, merged)), {"o": ("fp32", tile, out)})
    return files


def rotary_cached():
    """Two query heads per key head. Four last-token positions permute all cache slots."""
    q, k = values(32, 1), values(16, 2)
    cos, sin = values(8, 3), values(8, 4)
    table, lengths = [1, 0, 0, 1, 0, 1, 1, 0], [1, 4, 2, 3]

    def rotate(xs, heads):
        result = xs.copy()
        for i in range(4):
            for head in range(heads):
                for d in range(2):
                    a = 4 * (i * heads + head) + d
                    c, s = cos[i * 2 + d], sin[i * 2 + d]
                    result[a] = xs[a] * c - xs[a + 2] * s
                    result[a + 2] = xs[a] * s + xs[a + 2] * c
        return result

    keys = rotate(k, 1)
    cache = [None] * 16
    for i, n in enumerate(lengths):
        block, offset = divmod(n - 1, 2)
        pos = 4 * (2 * table[i * 2 + block] + offset)
        assert cache[pos] is None
        cache[pos:pos + 4] = keys[4 * i:4 * i + 4]
    strides = dict(q_token_stride=8, q_head_stride=4, k_token_stride=4, k_head_stride=4,
                   head_dim_stride=1, cos_token_stride=2, cos_stride=1, sin_token_stride=2,
                   sin_stride=1, cacheb_stride=8, cacheh_stride=8, cachebs_stride=4, cached_stride=1,
                   bts_stride=2, btb_stride=1, block_size=2, q_total_tokens=4)
    return case("rotary_emb_nopad", "fused_rotary_embedding_kernel_v2",
                "VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.cachedKernel", [2, 4],
                dict(Q_HEAD_NUM=2, K_HEAD_NUM=1, HEAD_DIM=4, BLOCK_PAIRS=2),
                ["q", "k", "cos", "sin", "kv_cache", "BLOCK_TABLES", "context_lengths", *strides.items()],
                dict(q=("fp32", [4, 2, 4], q), k=("fp32", [4, 1, 4], k), cos=("fp32", [4, 2], cos),
                     sin=("fp32", [4, 2], sin), BLOCK_TABLES=("int64", [4, 2], table),
                     context_lengths=("int64", [4], lengths)),
                dict(q=("fp32", [4, 2, 4], rotate(q, 2)), kv_cache=("fp32", [2, 1, 2, 4], cache)),
                "binary64", name="rotary_emb_nopad_cached")


def recurrent_backward(delta):
    """Forward state replay and reverse adjoints. Delta takes the saved value residual as v."""
    shape, state = [1, 2, 3, 2], [1, 2, 2, 2]
    q, k, v, do, beta = (values(12, seed, 0.5) for seed in range(5))
    h0, dht = values(8, 7), values(8, 8)
    dq, dk, dv, dbeta = ([0.0] * 12 for _ in range(4))
    dh0 = []
    for head in range(2):
        decay = 1.0 if delta else 1 - 2 ** (-5 - head)
        h = h0[head * 4:head * 4 + 4]
        dh = dht[head * 4:head * 4 + 4]
        for step in (2, 1, 0):
            a = 6 * head + step * 2
            for d in range(2):
                for e in range(2):
                    idx = 2 * d + e
                    dh[idx] += 0.5 * q[a + d] * do[a + e]
                    dk[a + d] += dh[idx] * v[a + e] * (beta[a + e] if delta else 1)
                    dv[a + e] += dh[idx] * k[a + d]
            if delta:
                for e in range(2):
                    dbeta[a + e] = dv[a + e] * v[a + e]
                    dv[a + e] *= beta[a + e]
                dh = [x - k[a + i // 2] * dv[a + i % 2] for i, x in enumerate(dh)]
            else:
                dh = [x * decay for x in dh]
        dh0.extend(dh)
        for step in range(3):
            a = 6 * head + step * 2
            for d in range(2):
                for e in range(2):
                    idx = 2 * d + e
                    if delta:
                        dk[a + d] -= dv[a + e] * h[idx]
                    h[idx] = decay * h[idx] + k[a + d] * v[a + e] * (beta[a + e] if delta else 1)
                    dq[a + d] += h[idx] * do[a + e] * 0.5
    inputs = {p: ("fp32", shape, x) for p, x in zip(("q", "k", "v", "do"), (q, k, v, do))}
    outputs = {p: ("fp32", [1, *shape], x) for p, x in zip(("dq", "dk", "dv"), (dq, dk, dv))}
    if delta:
        task, fn = "fused_recurrent_delta", "fused_recurrent_bwd_kernel"
        ns = "FusedRecurrentDelta.Runtime"
        inputs.update(beta=("fp32", shape, beta), dht=("fp32", state, dht), h0=("fp32", state, h0))
        outputs.update(dh0=("fp32", state, dh0), dbeta=("fp32", [1, 1, *shape], dbeta))
        args = "q k v beta dht dh0 do dq dk dv dbeta h0".split()
        scalars = dict(s_qk_h=6, s_vo_h=6, NK=1, scale=0.5, B=1, H=2, T=3)
        constants = dict(K=2, V=2, BK=2, BV=2, USE_INITIAL_STATE=1, IS_HEADWISE_BETA=1, USE_DH0=1, USE_DHT=1)
    else:
        task, fn = "fused_recurrent_retention", "fused_recurrent_retention_bwd_kernel"
        ns = "FusedRecurrentRetention.Surface"
        inputs.update(initial_state=("fp32", state, h0), d_final_state=("fp32", state, dht))
        args = "q k v do dq dk dv initial_state d_final_state".split()
        scalars = dict(s_do_b=12, s_do_h=6, s_do_t=2, s_do_d=1, s_df_b=8, s_df_h=4, s_df_k=2, s_df_v=1,
                       s_qk_h=6, s_qk_t=2, s_qk_d=1, s_vo_h=6, s_vo_t=2, s_vo_d=1, B=1, H=2, T=3, scale=0.5)
        constants = dict(BK=2, BV=2, DK=2, DV=2, USE_INITIAL_STATE=1, USE_FINAL_GRAD=1)
    return case(task, fn, "VeriTile.Bench.Repairs." + ns + ".backwardKernel", [1, 1, 2], constants,
                [*args, *scalars.items()], inputs, outputs, "binary64", name=task + "_backward")


def gated_history():
    """Key-side cumulative gates, two full chunks per head, both state ports enabled."""
    k, v, g = (values(16, seed, 0.25) for seed in range(3))
    h0, history, final = values(8, 3), [], []
    for head in range(2):
        h = h0[4 * head:4 * head + 4]
        for chunk in range(2):
            start = 8 * head + 4 * chunk
            history.extend(h)
            for d in range(2):
                gn = g[start + 2 + d]
                for e in range(2):
                    h[2 * d + e] = h[2 * d + e] * math.exp(gn) + sum(
                        k[i + d] * math.exp(gn - g[i + d]) * v[i + e] for i in (start, start + 2))
        final.extend(h)
    shape, state = [1, 2, 4, 2], [1, 2, 2, 2]
    strides = dict(s_k_h=8, s_k_t=2, s_k_d=1, s_v_h=8, s_v_t=2, s_v_d=1, s_h_h=8, s_h_t=2, s_h_d=1)
    return case("chunk_gated_attention", "chunk_gated_abc_fwd_kernel_h",
                "VeriTile.Bench.Repairs.ChunkGatedAttention.NativeSource.hKernel", [2],
                dict(T=4, K=2, V=2, BT=2, BK=2, BV=2, NT=2, PROGRAM_BASE=0,
                     GATEK=1, USE_INITIAL_STATE=1, STORE_FINAL_STATE=1),
                ["k", "v", "g", "h", "h0", "ht", *strides.items()],
                dict(k=("fp32", shape, k), v=("fp32", shape, v), g=("fp32", shape, g), h0=("fp32", state, h0)),
                dict(h=("fp32", shape, history), ht=("fp32", state, final)),
                "binary64", name="chunk_gated_attention_h")


def chunk_secondaries(task):
    """Two short chunks, including a one-step tail, in each of two heads.
    The reverse pass saves the adjoint *before* propagating across a chunk.
    """
    linear, ops = task == "chunk_linear_attn", task == "chunk_retention_ops"
    shape, history, state = [1, 2, 3, 2], [1, 2, 4, 2], [1, 2, 2, 2]
    q, k, v, do = (values(12, seed, 0.5) for seed in range(4))
    h, terminal = values(16, 4), values(8, 5)
    dh, initial = [0.0] * 16, [0.0] * 8
    o, dq, dk, dv = ([0.0] * 12 for _ in range(4))
    for head in range(2):
        decay = 1.0 if linear else 1 - 2 ** (-5 - head)
        carry = terminal[4 * head:4 * head + 4]
        for chunk in (1, 0):
            off = 8 * head + 4 * chunk
            dh[off:off + 4] = list(map(f32, carry))  # Re-read by the separate dqkv launch.
            length = 1 if chunk else 2
            carry = [x * decay ** length for x in carry]
            start = 6 * head + 4 * chunk
            for i in range(length):
                a = start + i * 2
                left, right = 0.5 * decay ** (i + 1), decay ** (length - 1 - i)
                for d in range(2):
                    for e in range(2):
                        idx = off + 2 * d + e
                        carry[2 * d + e] += left * q[a + d] * do[a + e]
                        o[a + e] += left * q[a + d] * h[idx]
                        dq[a + d] += left * do[a + e] * h[idx]
                        dk[a + d] += right * v[a + e] * dh[idx]
                        dv[a + e] += right * k[a + d] * dh[idx]
                for j in range(i + 1):
                    b = start + 2 * j
                    factor = 0.5 * decay ** (i - j)
                    score = factor * sum(q[a + d] * k[b + d] for d in range(2))
                    ds = factor * sum(do[a + e] * v[b + e] for e in range(2))
                    for d in range(2):
                        o[a + d] += score * v[b + d]
                        dq[a + d] += ds * k[b + d]
                        dk[b + d] += ds * q[a + d]
                        dv[b + d] += score * do[a + d]
        initial[4 * head:4 * head + 4] = carry

    labels = dict(q="query", k="key", v="value", h="history", o="output", do="incoming",
                  dh="historyGradient", dht="terminalGradient", dh0="initialGradient",
                  dq="queryGradient", dk="keyGradient", dv="valuePartials")
    ns = ("ChunkLinearAttn" if linear else "ChunkRetentionOps.Whole001.Source" if ops
          else "ChunkRetention.Whole001.Kernels")
    strides = [("s_qk_h", 6), ("s_qk_t", 2), ("s_qk_d", 1), ("s_vo_h", 6), ("s_vo_t", 2),
               ("s_vo_d", 1), ("s_h_h", 8), ("s_h_t", 2), ("scale", 0.5)]
    dims = {**({} if linear else {"H": 2}), "T": 3, "K": 2, "V": 2, "BT": 2, "BK": 2, "BV": 2}

    def launch(suffix, kernel, params, ins, outs, **extra):
        def ports(data):
            return {labels[p] if linear else p: ("fp32", dims, vals) for p, (dims, vals) in data.items()}
        name = task + "_" + suffix
        fn = ("chunk_linear_attn" if linear else "chunk_retention") + "_" + suffix.replace("_", "_kernel_")
        args = [labels[p] if linear else p for p in params]
        files = case(task, fn, "VeriTile.Bench.Repairs." + ns + "." + kernel + "Kernel",
                     [1, 1 if suffix == "bwd_dh" else 2, 2], {**dims, **extra}, [*args, *strides],
                     ports(ins), ports(outs), "binary64", name=name)
        if linear:
            path = SPECS / "schedules" / (name + ".json")
            spec = json.loads(files[path])
            for arg, param in zip(spec["arguments"], params):
                arg["parameter"] = param
            files[path] = (json.dumps(spec, indent=2) + "\n").encode()
        return files

    base = dict(q=(shape, q), k=(shape, k), v=(shape, v), h=(history, h))
    files = launch("fwd_o", "forwardO", [*base, "o"], base, dict(o=(shape, o)))
    dt = "dht" if linear else "d_ht"
    inputs = {"q": (shape, q), "do": (shape, do), dt: (state, terminal)}
    outputs = {"dh": (history, dh)}
    flags = {"USE_FINAL_GRADIENT" if linear else "USE_FINAL_GRAD": 1}
    if linear or ops:
        outputs["dh0" if linear else "d_h0"] = (state, initial)
        flags["STORE_INITIAL_GRADIENT" if linear else "STORE_INITIAL_GRAD"] = 1
    files |= launch("bwd_dh", "backwardH", ["q", "do", "dh", dt, *list(outputs)[1:]],
                    inputs, outputs, NT=2, **flags)
    inputs = dict(**base, do=(shape, do), dh=(history, dh))
    files |= launch("bwd_dqkv", "backwardQKV", [*inputs, "dq", "dk", "dv"], inputs,
                    dict(dq=(shape, dq), dk=(shape, dk), dv=([1, *shape], dv)), NT=2)
    return files


def chunk_linear_attn():
    """`chunk_linear_attn_fwd_kernel_h` (host: BT = 64, BK/BV = min(64, next_pow2)): grid
    (NK, NV, B * H); T = 80 leaves a 16-row tail chunk, K = V = 65 give two 64-wide blocks per
    axis, the second masked. The Lean mirror names its regions key/value/history/initial/final,
    so the spec's buffers carry those names under the source parameters k/v/h/h0/ht."""
    carrier = "binary64"
    B, H, T, K, V = 1, 2, 80, 65, 65
    BT, BK, BV = 64, 64, 64
    NT, NK, NV = -(-T // BT), -(-K // BK), -(-V // BV)
    k = values(B * H * T * K, 21)
    v = values(B * H * T * V, 22)
    h0 = values(B * H * K * V, 23)
    h = [0.0] * (B * H * NT * K * V)
    ht = [0.0] * (B * H * K * V)
    for i_bh in range(B * H):
        for i_k in range(NK):
            for i_v in range(NV):
                rows = [i_k * BK + r for r in range(BK)]
                cols = [i_v * BV + c for c in range(BV)]
                b_h = [[h0[i_bh * K * V + r * V + c] if r < K and c < V else 0.0 for c in cols]
                       for r in rows]
                for i_t in range(NT):
                    for a, r in enumerate(rows):
                        for b, c in enumerate(cols):
                            if r < K and c < V:
                                h[i_bh * NT * K * V + i_t * K * V + r * V + c] = f32(b_h[a][b])
                    ts = [i_t * BT + j for j in range(BT)]
                    b_k = [[k[i_bh * T * K + t * K + r] if r < K and t < T else 0.0 for t in ts]
                           for r in rows]
                    b_v = [[v[i_bh * T * V + t * V + c] if t < T and c < V else 0.0 for c in cols]
                           for t in ts]
                    for a in range(BK):
                        for b in range(BV):
                            acc = 0.0
                            for j in range(BT):
                                acc = acc + b_k[a][j] * b_v[j][b]
                            b_h[a][b] = b_h[a][b] + acc
                for a, r in enumerate(rows):
                    for b, c in enumerate(cols):
                        if r < K and c < V:
                            ht[i_bh * K * V + r * V + c] = f32(b_h[a][b])
    files = case(
        "chunk_linear_attn", "chunk_linear_attn_fwd_kernel_h",
        "VeriTile.Bench.Repairs.ChunkLinearAttn.forwardHKernel",
        [NK, NV, B * H],
        {"T": T, "K": K, "V": V, "BT": BT, "BK": BK, "BV": BV, "NT": NT,
         "USE_INITIAL_STATE": 1, "STORE_FINAL_STATE": 1},
        ["key", "value", "history", "initial", "final",
         ["s_qk_h", T * K], ["s_qk_t", K], ["s_qk_d", 1], ["s_vo_h", T * V], ["s_vo_t", V],
         ["s_vo_d", 1], ["s_h_h", NT * K * V], ["s_h_t", V]],
        {"key": ("fp32", [B, H, T, K], k), "value": ("fp32", [B, H, T, V], v),
         "initial": ("fp32", [B, H, K, V], h0)},
        {"history": ("fp32", [B, H, NT * K, V], h), "final": ("fp32", [B, H, K, V], ht)},
        carrier)
    spec_path = SPECS / "chunk_linear_attn.json"
    spec = json.loads(files[spec_path])
    for arg, parameter in zip(spec["arguments"], ["k", "v", "h", "h0", "ht"]):
        arg["parameter"] = parameter
    files[spec_path] = (json.dumps(spec, indent=2) + "\n").encode()
    return files


def chunk_retention():
    """`chunk_retention_fwd_kernel_h` (host `_plan`: BT = 64, BK/BV = max(16, min(64, next_pow2))):
    grid (NK, NV, B * H); T = 80 leaves a 16-row tail chunk, K = V = 65 give two 64-wide blocks
    per axis, the second masked."""
    carrier = "binary64"
    B, H, T, K, V = 1, 2, 80, 65, 65
    BT, BK, BV = 64, 64, 64
    NT, NK, NV = -(-T // BT), -(-K // BK), -(-V // BV)
    k = values(B * H * T * K, 11)
    v = values(B * H * T * V, 12)
    h0 = values(B * H * K * V, 13)
    h = [0.0] * (B * H * NT * K * V)
    ht = [0.0] * (B * H * K * V)
    for i_bh in range(B * H):
        b_b = log2(1 - exp2(-5 - (i_bh % H) * 1.0))
        for i_k in range(NK):
            for i_v in range(NV):
                rows = [i_k * BK + r for r in range(BK)]
                cols = [i_v * BV + c for c in range(BV)]
                b_h = [[h0[i_bh * K * V + r * V + c] if r < K and c < V else 0.0 for c in cols]
                       for r in rows]
                d_b = exp2(BT * b_b)
                d_i = [exp2((BT - j - 1) * b_b) for j in range(BT)]
                for i_t in range(NT):
                    for a, r in enumerate(rows):
                        for b, c in enumerate(cols):
                            if r < K and c < V:
                                h[i_bh * NT * K * V + i_t * K * V + r * V + c] = f32(b_h[a][b])
                    ts = [i_t * BT + j for j in range(BT)]
                    b_k = [[k[i_bh * T * K + t * K + r] if r < K and t < T else 0.0 for t in ts]
                           for r in rows]
                    b_v = [[v[i_bh * T * V + t * V + c] if t < T and c < V else 0.0 for c in cols]
                           for t in ts]
                    if i_t == NT - 1 and T % BT != 0:
                        d_b = exp2((T % BT) * b_b)
                        d_i = [exp2(((T % BT) - j - 1) * b_b) for j in range(BT)]
                    for a in range(BK):
                        for b in range(BV):
                            acc = 0.0
                            for j in range(BT):
                                acc = acc + b_k[a][j] * (b_v[j][b] * d_i[j])
                            b_h[a][b] = d_b * b_h[a][b] + acc
                for a, r in enumerate(rows):
                    for b, c in enumerate(cols):
                        if r < K and c < V:
                            ht[i_bh * K * V + r * V + c] = f32(b_h[a][b])
    return case(
        "chunk_retention", "chunk_retention_fwd_kernel_h",
        "VeriTile.Bench.Repairs.ChunkRetention.Whole001.Kernels.forwardHKernel",
        [NK, NV, B * H],
        {"H": H, "T": T, "K": K, "V": V, "BT": BT, "BK": BK, "BV": BV, "NT": NT,
         "USE_INITIAL_STATE": 1, "STORE_FINAL_STATE": 1},
        ["k", "v", "h", "initial_state", "final_state",
         ["s_qk_h", T * K], ["s_qk_t", K], ["s_qk_d", 1], ["s_vo_h", T * V], ["s_vo_t", V],
         ["s_vo_d", 1], ["s_h_h", NT * K * V], ["s_h_t", V]],
        {"k": ("fp32", [B, H, T, K], k), "v": ("fp32", [B, H, T, V], v),
         "initial_state": ("fp32", [B, H, K, V], h0)},
        {"h": ("fp32", [B, H, NT * K, V], h), "final_state": ("fp32", [B, H, K, V], ht)},
        carrier)


def chunk_retention_ops():
    """`chunk_retention_fwd_kernel_h` of chunk_retention_ops (host `chunk_fwd_h_fn`: BT = 64,
    BK/BV = max(16, min(64, next_pow2))):
    grid (NK, NV, B * H); T = 80 leaves a 16-row tail chunk, K = V = 65 give two 64-wide blocks
    per axis, the second masked."""
    carrier = "binary64"
    B, H, T, K, V = 1, 2, 80, 65, 65
    BT, BK, BV = 64, 64, 64
    NT, NK, NV = -(-T // BT), -(-K // BK), -(-V // BV)
    k = values(B * H * T * K, 31)
    v = values(B * H * T * V, 32)
    h0 = values(B * H * K * V, 33)
    h = [0.0] * (B * H * NT * K * V)
    ht = [0.0] * (B * H * K * V)
    for i_bh in range(B * H):
        b_b = log2(1 - exp2(-5 - (i_bh % H) * 1.0))
        for i_k in range(NK):
            for i_v in range(NV):
                rows = [i_k * BK + r for r in range(BK)]
                cols = [i_v * BV + c for c in range(BV)]
                b_h = [[h0[i_bh * K * V + r * V + c] if r < K and c < V else 0.0 for c in cols]
                       for r in rows]
                d_b = exp2(BT * b_b)
                d_i = [exp2((BT - j - 1) * b_b) for j in range(BT)]
                for i_t in range(NT):
                    for a, r in enumerate(rows):
                        for b, c in enumerate(cols):
                            if r < K and c < V:
                                h[i_bh * NT * K * V + i_t * K * V + r * V + c] = f32(b_h[a][b])
                    ts = [i_t * BT + j for j in range(BT)]
                    b_k = [[k[i_bh * T * K + t * K + r] if r < K and t < T else 0.0 for t in ts]
                           for r in rows]
                    b_v = [[v[i_bh * T * V + t * V + c] if t < T and c < V else 0.0 for c in cols]
                           for t in ts]
                    if i_t == NT - 1 and T % BT != 0:
                        d_b = exp2((T % BT) * b_b)
                        d_i = [exp2(((T % BT) - j - 1) * b_b) for j in range(BT)]
                    for a in range(BK):
                        for b in range(BV):
                            acc = 0.0
                            for j in range(BT):
                                acc = acc + b_k[a][j] * (b_v[j][b] * d_i[j])
                            b_h[a][b] = d_b * b_h[a][b] + acc
                for a, r in enumerate(rows):
                    for b, c in enumerate(cols):
                        if r < K and c < V:
                            ht[i_bh * K * V + r * V + c] = f32(b_h[a][b])
    return case(
        "chunk_retention_ops", "chunk_retention_fwd_kernel_h",
        "VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.Source.forwardHKernel",
        [NK, NV, B * H],
        {"H": H, "T": T, "K": K, "V": V, "BT": BT, "BK": BK, "BV": BV, "NT": NT,
         "USE_INITIAL_STATE": 1, "STORE_FINAL_STATE": 1},
        ["k", "v", "h", "h0", "ht",
         ["s_qk_h", T * K], ["s_qk_t", K], ["s_qk_d", 1], ["s_vo_h", T * V], ["s_vo_t", V],
         ["s_vo_d", 1], ["s_h_h", NT * K * V], ["s_h_t", V]],
        {"k": ("fp32", [B, H, T, K], k), "v": ("fp32", [B, H, T, V], v),
         "h0": ("fp32", [B, H, K, V], h0)},
        {"h": ("fp32", [B, H, NT * K, V], h), "ht": ("fp32", [B, H, K, V], ht)},
        carrier)


def diag_ssm_triton():
    """`diag_ssm_forward_kernel` (real FP32 path of `_ssm_forward.forward`): BLOCK_SIZE = 128
    (class constant), grid (cdiv(batch_size * dim, BLOCK_SIZE),); Lambda is indexed by
    column % dim."""
    carrier = "binary64"
    a = Arith(carrier)
    length, batch, dim, block = 2, 4, 50, 128
    n = batch * dim
    s = values(n, 61)
    x = values(length * n, 62)
    lam = values(dim, 63, 0.5)
    y = [0.0] * (length * n)
    for col in range(n):
        state = s[col]
        for t in range(length):
            state = a.op(a.op(state * lam[col % dim]) + x[t * n + col])
            y[t * n + col] = f32(state)
    return case(
        "diag_ssm_triton", "diag_ssm_forward_kernel",
        "VeriTile.Bench.Repairs.DiagSsmTriton.forwardKernel",
        [(n + block - 1) // block],
        {"BLOCK_SIZE": block},
        ["s_ptr", "x_ptr", "lambda_ptr", "y_ptr", ["length", length], ["batch_size", batch],
         ["dim", dim]],
        {"s_ptr": ("fp32", [batch, dim], s), "x_ptr": ("fp32", [length, batch, dim], x),
         "lambda_ptr": ("fp32", [dim], lam)},
        {"y_ptr": ("fp32", [length, batch, dim], y)},
        carrier)


def diag_ssm_secondary(is_complex, backward):
    """Use a complex adjoint oracle. grad_lambda is per batch before host reduction."""
    length, batch, dim, block = 2, 4, 50, 128
    n = batch * dim

    def samples(size, salt):
        re = values(size, salt, 0.5)
        if not is_complex:
            return re
        return list(map(complex, re, values(size, salt + 6, 0.25)))

    def port(shape, data):
        if is_complex:
            data = [v for z in data for v in (z.real, z.imag)]
            shape = [*shape, 2]
        return "fp32", shape, list(map(f32, data))

    s, x, lam = samples(n, 61), samples(length * n, 62), samples(dim, 63)
    y = []
    for t in range(length):
        prev = s if t == 0 else y[-n:]
        y.extend(prev[i] * lam[i % dim] + x[t * n + i] for i in range(n))
    state, seq = [batch, dim], [length, batch, dim]
    if backward:
        # The backward launch reads saved FP32 values, even in binary64 mode.
        y = [complex(f32(z.real), f32(z.imag)) if is_complex else f32(z) for z in y]
        dy = samples(length * n, 64)
        ds, dx, dl = [0.0] * n, [0.0] * (length * n), [0.0] * n
        for t in reversed(range(length)):
            for i in range(n):
                j = t * n + i
                prev = y[j - n] if t else s[i]
                dx[j] = ds[i] + dy[j]
                dl[i] += dx[j] * prev.conjugate()
                ds[i] = dx[j] * lam[i % dim].conjugate()
        inputs = {"s_ptr": port(state, s), "lambda_ptr": port([dim], lam),
                  "y_ptr": port(seq, y), "grad_y_ptr": port(seq, dy)}
        outputs = {"grad_s_ptr": port(state, ds), "grad_x_ptr": port(seq, dx),
                   "grad_lambda_ptr": port(state, dl)}
        args = ["s_ptr", "lambda_ptr", "y_ptr", *outputs, "grad_y_ptr"]
    else:
        inputs = {"s_ptr": port(state, s), "x_ptr": port(seq, x), "lambda_ptr": port([dim], lam)}
        outputs = {"y_ptr": port(seq, y)}
        args = ["s_ptr", "x_ptr", "y_ptr", "lambda_ptr"]
    direction = "backward" if backward else "forward"
    suffix = "_complex" if is_complex else ""
    kernel = ("complex" + direction.title() if is_complex else direction) + "Kernel"
    return case("diag_ssm_triton", "diag_ssm_" + direction + "_kernel" + suffix,
                "VeriTile.Bench.Repairs.DiagSsmTriton." + kernel, [(n + block - 1) // block],
                {"BLOCK_SIZE": block}, [*args, ["length", length], ["batch_size", batch], ["dim", dim]],
                inputs, outputs, "binary64", name="diag_ssm_triton_" + direction + suffix)


def fast_rope_embedding(backward=False):
    """`_rope_embedding` (ROPE_GROUP_SIZE = 4 is a kernel-local constant): grid (rows, head groups of ROPE_GROUP_SIZE = 4)."""
    carrier = "binary64"
    a = Arith(carrier)
    batch, seq, heads, dim = 2, 2, 5, 6
    half, block, rows = dim // 2, 4, batch * seq
    q = values(rows * heads * dim, 1)
    cos = values(seq * half, 2)
    sin = values(seq * half, 3)
    out = list(q)
    for row in range(rows):
        for head in range(heads):
            for j in range(half):
                first = row * heads * dim + head * dim + j
                c, s = cos[(row % seq) * half + j], sin[(row % seq) * half + j]
                q1, q2 = q[first], q[first + half]
                if backward:
                    s = -s
                out[first] = a.op(a.op(q1 * c) - a.op(q2 * s))
                out[first + half] = a.op(a.op(q2 * c) + a.op(q1 * s))
    out = [f32(x) for x in out]
    return case(
        "fast_rope_embedding", "_rope_embedding",
        "VeriTile.Bench.Repairs.FastRopeEmbedding.Kernels.ropeForKernel",
        [rows, (heads + 3) // 4],
        {"head_dim": dim, "n_heads": heads, "BACKWARD_PASS": int(backward), "BLOCK_SIZE": block},
        ["Q", ["Q_row_stride", heads * dim], "cos", ["cos_row_stride", half],
         "sin", ["sin_row_stride", half], ["seqlen", seq]],
        {"Q": ("fp32", [rows, heads * dim], q), "cos": ("fp32", [seq, half], cos),
         "sin": ("fp32", [seq, half], sin)},
        {"Q": ("fp32", [rows, heads * dim], out)},
        carrier, name="fast_rope_embedding_backward" if backward else None)


def fused_recurrent_delta():
    """`fused_recurrent_fwd_kernel` as `FusedRecurrentFunction.forward` launches it with a
    per-step beta [B, H, T] (IS_HEADWISE_BETA = 0), an initial state, a stored final state
    and an explicit scale 0.375: BK = next_power_of_2(K), BV = min(next_power_of_2(V), 8),
    grid (cdiv(V, BV), cdiv(K, BK) = 1, B * H). The kernel writes v - h k back into v."""
    carrier = "binary64"
    b, h, t, kd, vd, scale = 1, 2, 3, 5, 10, 0.375
    bk, bv = 8, 8
    bh = b * h
    q = values(bh * t * kd, 31)
    k = values(bh * t * kd, 32, 0.5)
    v = values(bh * t * vd, 33)
    beta = values(bh * t, 34, 0.5)
    h0 = values(bh * kd * vd, 35, 0.5)
    v_out, o, ht = list(v), [0.0] * (bh * t * vd), [0.0] * (bh * kd * vd)
    for i in range(bh):
        for j in range(vd):
            state = [0.0 + h0[i * kd * vd + c * vd + j] for c in range(kd)]
            for step in range(t):
                kq = i * t * kd + step * kd
                kv = i * t * vd + step * vd + j
                b_k = k[kq:kq + kd]
                b_q = [x * scale for x in q[kq:kq + kd]]
                minus = 0.0
                for c in range(kd):
                    minus = minus + state[c] * b_k[c]
                b_v = v[kv] - minus
                v_out[kv] = f32(b_v)
                b_v = b_v * beta[i * t + step]
                state = [state[c] + b_k[c] * b_v for c in range(kd)]
                acc = 0.0
                for c in range(kd):
                    acc = acc + state[c] * b_q[c]
                o[kv] = f32(acc)
            for c in range(kd):
                ht[i * kd * vd + c * vd + j] = f32(state[c])
    return case(
        "fused_recurrent_delta", "fused_recurrent_fwd_kernel",
        "VeriTile.Bench.Repairs.FusedRecurrentDelta.Runtime.forwardKernel",
        [(vd + bv - 1) // bv, (kd + bk - 1) // bk, bh],
        {"K": kd, "V": vd, "BK": bk, "BV": bv, "USE_INITIAL_STATE": 1,
         "STORE_FINAL_STATE": 1, "IS_HEADWISE_BETA": 0},
        ["q", "k", "v", "beta", "o", "h0", "ht", ["s_qk_h", t * kd], ["s_vo_h", t * vd],
         ["scale", scale], ["B", b], ["H", h], ["T", t]],
        {"q": ("fp32", [b, h, t, kd], q), "k": ("fp32", [b, h, t, kd], k),
         "v": ("fp32", [b, h, t, vd], v), "beta": ("fp32", [b, h, t], beta),
         "h0": ("fp32", [b, h, kd, vd], h0)},
        {"v": ("fp32", [b, h, t, vd], v_out), "o": ("fp32", [1, b, h, t, vd], o),
         "ht": ("fp32", [b, h, kd, vd], ht)},
        carrier)


def fused_recurrent_hgrn(backward=False):
    """`fused_recurrent_hgrn_fwd_kernel` with an initial state and a stored final state
    (`FusedRecurrentHGRNFunction.forward` with `initial_state` and `output_final_state=True`):
    grid (cdiv(D, BD), B * H), BD = 32 (smallest autotune config)."""
    carrier = "binary64"
    a = Arith(carrier)
    b, h, t, d, bd = 2, 1, 3, 40, 32
    bh = b * h
    x = values(bh * t * d, 21)
    g = values(bh * t * d, 22, 0.5)
    h0 = values(bh * d, 23)
    o, ht = [0.0] * (bh * t * d), [0.0] * (bh * d)
    for i in range(bh):
        for j in range(d):
            state = a.op(0.0 + h0[i * d + j])
            for step in range(t):
                k = (i * t + step) * d + j
                state = a.op(a.op(g[k] * state) + x[k])
                o[k] = f32(state)
            ht[i * d + j] = f32(state)
    if backward:
        # Use the saved FP32 outputs and supply both optional ports.
        do, dht = values(len(o), 24), values(len(ht), 25)
        dx, dg = [0.0] * len(o), [0.0] * len(o)
        for i in range(bh):
            for j in range(d):
                carry = dht[i * d + j]
                for step in reversed(range(t)):
                    k = (i * t + step) * d + j
                    prev = o[k - d] if step else h0[i * d + j]
                    carry += do[k]
                    dx[k], dg[k] = f32(carry), f32(carry * prev)
                    carry *= g[k]
        seq, state = [b, h, t, d], [b, h, d]
        return case(
            "fused_recurrent_hgrn", "fused_recurrent_hgrn_bwd_kernel",
            "VeriTile.Bench.Repairs.FusedRecurrentHgrn.backwardKernel",
            [(d + bd - 1) // bd, bh],
            {"T": t, "D": d, "BD": bd, "USE_INITIAL_STATE": 1, "USE_FINAL_GRAD": 1},
            ["g", "o", "dx", "dg", "do", "h0", "dht"],
            {"g": ("fp32", seq, g), "o": ("fp32", seq, o), "do": ("fp32", seq, do),
             "h0": ("fp32", state, h0), "dht": ("fp32", state, dht)},
            {"dx": ("fp32", seq, dx), "dg": ("fp32", seq, dg)},
            carrier, name="fused_recurrent_hgrn_backward")
    return case(
        "fused_recurrent_hgrn", "fused_recurrent_hgrn_fwd_kernel",
        "VeriTile.Bench.Repairs.FusedRecurrentHgrn.forwardKernel",
        [(d + bd - 1) // bd, bh],
        {"T": t, "D": d, "BD": bd, "USE_INITIAL_STATE": 1, "STORE_FINAL_STATE": 1},
        ["x", "g", "o", "h0", "ht"],
        {"x": ("fp32", [b, h, t, d], x), "g": ("fp32", [b, h, t, d], g),
         "h0": ("fp32", [b, h, d], h0)},
        {"o": ("fp32", [b, h, t, d], o), "ht": ("fp32", [b, h, d], ht)},
        carrier)


def fused_recurrent_retention():
    """`fused_recurrent_retention_fwd_kernel` as `FusedRecurrentRetentionFunction.forward`
    launches it with an initial state and `output_final_state=True`: scale = DK ** -0.5
    (DK = 4 makes it 0.5, exact in FP32), BK = min(DK, 32), BV = min(DV, 32),
    grid (cdiv(DV, BV), cdiv(DK, BK), B * H); the per-head decay is 1 - 2 ** (-5 - i_h)."""
    carrier = "binary64"
    b, h, t, dk, dv = 1, 2, 3, 4, 40
    bk, bv = min(dk, 32), min(dv, 32)
    scale = dk ** -0.5
    bh = b * h
    q = values(bh * t * dk, 41)
    k = values(bh * t * dk, 42)
    v = values(bh * t * dv, 43)
    h0 = values(bh * dk * dv, 44)
    o, ht = [0.0] * (bh * t * dv), [0.0] * (bh * dk * dv)
    for i in range(bh):
        decay = 1 - 2.0 ** (-5 - (i % h) * 1.0)
        for j in range(dv):
            state = [0.0 + h0[i * dk * dv + c * dv + j] for c in range(dk)]
            for step in range(t):
                base = i * t * dk + step * dk
                b_k = k[base:base + dk]
                b_q = [x * scale for x in q[base:base + dk]]
                b_v = v[i * t * dv + step * dv + j]
                state = [decay * state[c] + b_k[c] * b_v for c in range(dk)]
                acc = 0.0
                for c in range(dk):
                    acc = acc + state[c] * b_q[c]
                o[i * t * dv + step * dv + j] = f32(acc)
            for c in range(dk):
                ht[i * dk * dv + c * dv + j] = f32(state[c])
    return case(
        "fused_recurrent_retention", "fused_recurrent_retention_fwd_kernel",
        "VeriTile.Bench.Repairs.FusedRecurrentRetention.Surface.forwardKernel",
        [(dv + bv - 1) // bv, (dk + bk - 1) // bk, bh],
        {"BK": bk, "BV": bv, "DK": dk, "DV": dv, "USE_INITIAL_STATE": 1,
         "STORE_FINAL_STATE": 1},
        ["q", "k", "v", "o", "initial_state", "final_state",
         ["s_qk_h", t * dk], ["s_qk_t", dk], ["s_qk_d", 1],
         ["s_vo_h", t * dv], ["s_vo_t", dv], ["s_vo_d", 1],
         ["B", b], ["H", h], ["T", t], ["scale", scale]],
        {"q": ("fp32", [b, h, t, dk], q), "k": ("fp32", [b, h, t, dk], k),
         "v": ("fp32", [b, h, t, dv], v), "initial_state": ("fp32", [b, h, dk, dv], h0)},
        {"o": ("fp32", [1, b, h, t, dv], o), "final_state": ("fp32", [b, h, dk, dv], ht)},
        carrier)


def fused_rotary_embedding():
    """`decoding_fused_rotary_embedding_kernel` as `decoding_fused_rotary_embedding(...,
    use_new_kcache_layout=True)` launches it: 4 decoding tokens, 4 Q heads over 2 K/V heads
    (KV_GROUP_NUM = 2), head width 6 split into x = 2 columns, cache of 2 blocks of 2 slots.
    The lengths and block tables send the 4 tokens to the 4 distinct (block, slot) pairs, so
    every cache element is written; cos/sin are 4 columns wide (pair mask on BLOCK_HALF = 4,
    width mask on BLOCK_DIM = 8). Grid (Q heads, tokens)."""
    carrier = "binary64"
    a = Arith(carrier)
    tokens, hq, hk, dim, split, blocks, bs, cols = 4, 4, 2, 6, 2, 2, 2, 4
    half, group = dim // 2, hq // hk
    q = values(tokens * hq * dim, 1)
    k = values(tokens * hk * dim, 2)
    v = values(tokens * hk * dim, 3)
    cos = values((tokens + 1) * cols, 4)
    sin = values((tokens + 1) * cols, 5)
    tables = [0, 1, 0, 0, 0, 1, 1, 1]  # [tokens, 2]
    lengths = [3, 2, 1, 4]

    def rotate(x, heads):
        out = list(x)
        for t in range(tokens):
            for h in range(heads):
                for j in range(half):
                    first = (t * heads + h) * dim + j
                    c, s = cos[t * cols + j], sin[t * cols + j]
                    x0, x1 = x[first], x[first + half]
                    out[first] = a.op(a.op(x0 * c) - a.op(x1 * s))
                    out[first + half] = a.op(a.op(x0 * s) + a.op(x1 * c))
        return out

    q_out, k_rot = rotate(q, hq), rotate(k, hk)
    k_cache = [None] * (blocks * hk * dim * bs)
    v_cache = [None] * (blocks * hk * bs * dim)
    for t in range(tokens):
        page, slot = divmod(lengths[t] - 1, bs)
        block = tables[t * 2 + page]
        for h in range(hk):
            for d in range(dim):
                src = (t * hk + h) * dim + d
                k_cache[((block * hk + h) * (dim // split) + d // split) * bs * split
                        + slot * split + d % split] = k_rot[src]
                v_cache[((block * hk + h) * bs + slot) * dim + d] = v[src]
    assert None not in k_cache and None not in v_cache
    return case(
        "fused_rotary_embedding", "decoding_fused_rotary_embedding_kernel",
        "VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Source.sourceKernel",
        [hq, tokens],
        {"KV_GROUP_NUM": group, "HEAD_DIM": dim, "BLOCK_HALF": 4, "BLOCK_DIM": 8},
        ["q", "k", "v", "cos", "sin", "k_cache", "v_cache", "BLOCK_TABLES", "context_lengths",
         ["x", split], ["q_token_stride", hq * dim], ["q_head_stride", dim], ["q_dim_stride", 1],
         ["k_token_stride", hk * dim], ["k_head_stride", dim], ["k_dim_stride", 1],
         ["v_token_stride", hk * dim], ["v_head_stride", dim], ["v_dim_stride", 1],
         ["cos_token_stride", cols], ["cos_stride", 1], ["sin_token_stride", cols],
         ["sin_stride", 1], ["length_stride", 1],
         ["kcb_stride", hk * dim * bs], ["kch_stride", dim * bs],
         ["kcsplit_x_stride", bs * split], ["kcs_stride", split], ["kcd_stride", 1],
         ["vcb_stride", hk * bs * dim], ["vch_stride", bs * dim], ["vcs_stride", dim],
         ["vcd_stride", 1], ["bts_stride", 2], ["btb_stride", 1], ["block_size", bs]],
        {"q": ("fp32", [tokens, hq, dim], q), "k": ("fp32", [tokens, hk, dim], k),
         "v": ("fp32", [tokens, hk, dim], v), "cos": ("fp32", [tokens + 1, cols], cos),
         "sin": ("fp32", [tokens + 1, cols], sin),
         "BLOCK_TABLES": ("int32", [tokens, 2], tables),
         "context_lengths": ("int32", [tokens], lengths)},
        {"q": ("fp32", [tokens, hq, dim], [f32(x) for x in q_out]),
         "k_cache": ("fp32", [blocks, hk, dim // split, bs, split], [f32(x) for x in k_cache]),
         "v_cache": ("fp32", [blocks, hk, bs, dim], v_cache)},
        carrier)


def fused_rwkv6_kernel():
    """`fused_recurrent_rwkv6_fwd_kernel` as `FusedRecurrentRWKV6Function.forward` launches it
    with an explicit scale 0.375, an initial state, `output_final_state=True` and
    `reverse=False` (the public wrapper's direction): BK = min(next_power_of_2(K), 32),
    BV = min(next_power_of_2(V), 32), grid (cdiv(V, BV), cdiv(K, BK), B * H),
    s_k_h = T * K, s_v_h = T * V."""
    carrier = "binary64"
    b, h, t, kd, vd, scale = 1, 2, 3, 5, 40, 0.375
    bk, bv = 8, 32
    bh = b * h
    q = values(bh * t * kd, 51)
    k = values(bh * t * kd, 52)
    v = values(bh * t * vd, 53)
    w = values(bh * t * kd, 54, 0.5)
    u = values(h * kd, 55)
    h0 = values(bh * kd * vd, 56)
    o, ht = [0.0] * (bh * t * vd), [0.0] * (bh * kd * vd)
    for i in range(bh):
        b_u = u[(i % h) * kd:(i % h + 1) * kd]
        for j in range(vd):
            state = [0.0 + h0[i * kd * vd + c * vd + j] for c in range(kd)]
            for step in range(t):
                base = i * t * kd + step * kd
                b_k = k[base:base + kd]
                b_q = [x * scale for x in q[base:base + kd]]
                b_w = [math.exp(x) for x in w[base:base + kd]]
                b_v = v[i * t * vd + step * vd + j]
                kv = [b_k[c] * b_v for c in range(kd)]
                acc = 0.0
                for c in range(kd):
                    acc = acc + (state[c] + kv[c] * b_u[c]) * b_q[c]
                state = [state[c] * b_w[c] for c in range(kd)]
                state = [state[c] + kv[c] for c in range(kd)]
                o[i * t * vd + step * vd + j] = f32(acc)
            for c in range(kd):
                ht[i * kd * vd + c * vd + j] = f32(state[c])
    return case(
        "fused_rwkv6_kernel", "fused_recurrent_rwkv6_fwd_kernel",
        "VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.originalKernel",
        [(vd + bv - 1) // bv, (kd + bk - 1) // bk, bh],
        {"B": b, "H": h, "T": t, "K": kd, "V": vd, "BK": bk, "BV": bv,
         "USE_INITIAL_STATE": 1, "STORE_FINAL_STATE": 1, "REVERSE": 0},
        ["q", "k", "v", "w", "u", "o", "h0", "ht", ["s_k_h", t * kd], ["s_v_h", t * vd],
         ["scale", scale]],
        {"q": ("fp32", [b, h, t, kd], q), "k": ("fp32", [b, h, t, kd], k),
         "v": ("fp32", [b, h, t, vd], v), "w": ("fp32", [b, h, t, kd], w),
         "u": ("fp32", [h, kd], u), "h0": ("fp32", [b, h, kd, vd], h0)},
        {"o": ("fp32", [1, b, h, t, vd], o), "ht": ("fp32", [b, h, kd, vd], ht)},
        carrier)


def rbe_triton_transform():
    """`rbe_triton` (`rbe_triton_wrapper`, THETA = 10000., BLOCK_SIZE_M = 2, BLOCK_SIZE_K =
    1024): grid (batch, cdiv(M, 2) * cdiv(K, 1024)); odd K > DIM = 128 exercises the imaginary
    tail mask and the `offs_n % DIM` wrap of the frequency helper."""
    carrier = "binary64"
    a = Arith(carrier)
    batch, m, k, pos, theta, dim = 2, 3, 131, 5, 10000.0, 128
    x = values(batch * m * k, 41)
    out = [0.0] * len(x)
    for b in range(batch):
        for row in range(m):
            token = pos + row  # start_token_position + pid_m * BLOCK_SIZE_M + lane
            for n in range(0, k, 2):
                freq = a.op(theta ** a.op((n % dim) / dim))
                angle = a.op(token / freq)
                c, s = a.op(math.cos(angle)), a.op(math.sin(angle))
                at = b * m * k + row * k + n
                real = x[at]
                imag = x[at + 1] if n + 1 < k else 0.0
                out[at] = a.op(a.op(real * c) - a.op(imag * s))
                if n + 1 < k:
                    out[at + 1] = a.op(a.op(real * s) + a.op(imag * c))
    out = [f32(v) for v in out]
    return case(
        "rbe_triton_transform", "rbe_triton",
        "VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.typedKernel",
        [batch, (m + 1) // 2 * ((k + 1023) // 1024)],
        {"THETA": theta, "BLOCK_SIZE_M": 2, "BLOCK_SIZE_K": 1024},
        ["x_ptr", "out_ptr", ["M", m], ["K", k],
         ["stride_x_batch", m * k], ["stride_x_m", k], ["stride_x_n", 1],
         ["stride_out_batch", m * k], ["stride_out_m", k], ["stride_out_n", 1],
         ["start_token_position", pos]],
        {"x_ptr": ("fp32", [batch, m, k], x)},
        {"out_ptr": ("fp32", [batch, m, k], out)},
        carrier)


def rope_backward_transform(backward=True):
    """`_triton_rope`: grid (batch * seq,), dQ/dK as
    [B,S,H,D]. Cos is a transposed [4,3] view of a [3,4] buffer (strides (1, 4)); Sin is a
    contiguous [4,3] table; both cover more positions than seq = 3."""
    carrier = "binary64"
    a = Arith(carrier)
    batch, seq, n_qh, n_kh, hd, table = 2, 3, 3, 2, 6, 4
    half, rows = hd // 2, batch * seq
    q = values(rows * n_qh * hd, 21)
    k = values(rows * n_kh * hd, 22)
    cos = values(half * table, 23)  # buffer [half, table]; cos[p][j] = cos_buf[j * table + p]
    sin = values(table * half, 24)  # buffer [table, half]; sin[p][j] = sin_buf[p * half + j]

    def rotate(x, heads):
        out = list(x)
        for row in range(rows):
            p = row % seq
            for head in range(heads):
                for j in range(half):
                    first = row * heads * hd + head * hd + j
                    c, s = cos[p + j * table], sin[p * half + j]
                    x1, x2 = x[first], x[first + half]
                    if backward:
                        s = -s
                    out[first] = a.op(a.op(x1 * c) - a.op(x2 * s))
                    out[first + half] = a.op(a.op(x2 * c) + a.op(x1 * s))
        return [f32(v) for v in out]

    return case(
        "rope_backward_transform", "_triton_rope",
        "VeriTile.Bench.Repairs.RopeBackwardTransform.Kernels.sourceKernel",
        [rows],
        {"bs": batch, "n_qh": n_qh, "n_kh": n_kh, "hd": hd, "pad_n_qh": 4, "pad_n_kh": 2,
         "pad_hd": 8, "BLOCK_SIZE": 4, "BACKWARD_PASS": int(backward)},
        ["q_ptr", ["q_row_stride", n_qh * hd], "k_ptr", ["k_row_stride", n_kh * hd],
         "cos", ["cos_row_stride", 1], ["cos_col_stride", table],
         "sin", ["sin_row_stride", half], ["sin_col_stride", 1], ["sl", seq]],
        {"q_ptr": ("fp32", [rows, n_qh * hd], q), "k_ptr": ("fp32", [rows, n_kh * hd], k),
         "cos": ("fp32", [half, table], cos), "sin": ("fp32", [table, half], sin)},
        {"q_ptr": ("fp32", [rows, n_qh * hd], rotate(q, n_qh)),
         "k_ptr": ("fp32", [rows, n_kh * hd], rotate(k, n_kh))},
        carrier, name="rope_backward_transform_forward" if not backward else None)


def rope_embedding(backward=False):
    """`_rope_embedding`: grid (rows, head groups of ROPE_GROUP_SIZE = 4)."""
    carrier = "binary64"
    a = Arith(carrier)
    batch, seq, heads, dim = 2, 2, 5, 6
    half, block, rows = dim // 2, 4, batch * seq
    q = values(rows * heads * dim, 1)
    cos = values(seq * half, 2)
    sin = values(seq * half, 3)
    out = list(q)
    for row in range(rows):
        for head in range(heads):
            for j in range(half):
                first = row * heads * dim + head * dim + j
                c, s = cos[(row % seq) * half + j], sin[(row % seq) * half + j]
                q1, q2 = q[first], q[first + half]
                if backward:
                    s = -s
                out[first] = a.op(a.op(q1 * c) - a.op(q2 * s))
                out[first + half] = a.op(a.op(q2 * c) + a.op(q1 * s))
    out = [f32(x) for x in out]
    return case(
        "rope_embedding", "_rope_embedding",
        "VeriTile.Bench.Repairs.RopeEmbedding.Kernels.ropeKernel",
        [rows, (heads + 3) // 4],
        {"head_dim": dim, "n_heads": heads, "BACKWARD_PASS": int(backward), "BLOCK_SIZE": block,
         "ROPE_GROUP_SIZE": 4},
        ["Q", ["Q_row_stride", heads * dim], "cos", ["cos_row_stride", half],
         "sin", ["sin_row_stride", half], ["seqlen", seq]],
        {"Q": ("fp32", [rows, heads * dim], q), "cos": ("fp32", [seq, half], cos),
         "sin": ("fp32", [seq, half], sin)},
        {"Q": ("fp32", [rows, heads * dim], out)},
        carrier, name="rope_embedding_backward" if backward else None)


def rope_transform(backward=False):
    """`_triton_rope`: grid (batch * seq,), Q/K as [B,S,H,D]."""
    carrier = "binary64"
    a = Arith(carrier)
    batch, seq, n_qh, n_kh, hd = 2, 3, 3, 2, 6
    half, rows = hd // 2, batch * seq
    q = values(rows * n_qh * hd, 11)
    k = values(rows * n_kh * hd, 12)
    cos = values(seq * half, 13)
    sin = values(seq * half, 14)

    def rotate(x, heads):
        out = list(x)
        for row in range(rows):
            for head in range(heads):
                for j in range(half):
                    first = row * heads * hd + head * hd + j
                    c, s = cos[(row % seq) * half + j], sin[(row % seq) * half + j]
                    x1, x2 = x[first], x[first + half]
                    if backward:
                        s = -s
                    out[first] = a.op(a.op(x1 * c) - a.op(x2 * s))
                    out[first + half] = a.op(a.op(x2 * c) + a.op(x1 * s))
        return [f32(v) for v in out]

    return case(
        "rope_transform", "_triton_rope",
        "VeriTile.Bench.Repairs.RopeTransform.Kernels.sourceKernel",
        [rows],
        {"bs": batch, "n_qh": n_qh, "n_kh": n_kh, "hd": hd, "pad_n_qh": 4, "pad_n_kh": 2,
         "pad_hd": 8, "BLOCK_SIZE": 4, "BACKWARD_PASS": int(backward)},
        ["q_ptr", ["q_row_stride", n_qh * hd], "k_ptr", ["k_row_stride", n_kh * hd],
         "cos", ["cos_row_stride", half], "sin", ["sin_row_stride", half], ["sl", seq]],
        {"q_ptr": ("fp32", [rows, n_qh * hd], q), "k_ptr": ("fp32", [rows, n_kh * hd], k),
         "cos": ("fp32", [seq, half], cos), "sin": ("fp32", [seq, half], sin)},
        {"q_ptr": ("fp32", [rows, n_qh * hd], rotate(q, n_qh)),
         "k_ptr": ("fp32", [rows, n_kh * hd], rotate(k, n_kh))},
        carrier, name="rope_transform_backward" if backward else None)


def rotary_emb():
    """`_rotary_kernel` (`rotary_emb_fwd`, partial_rotary_factor = 1.0): interleaved pairs,
    grid (cdiv(max heads, BLOCK_HEAD = 4), cdiv(tokens, BLOCK_SEQ = 16)), BLOCK_PAIRS =
    next_power_of_2(rotary_dim // 2). Cos/Sin tables are wider than rotary_dim."""
    carrier = "binary64"
    a = Arith(carrier)
    tokens, heads_q, heads_k, width, cos_w, sin_w = 17, 5, 2, 6, 7, 8
    rotary = width
    q = values(tokens * heads_q * width, 31)
    k = values(tokens * heads_k * width, 32)
    cos = values(tokens * cos_w, 33)
    sin = values(tokens * sin_w, 34)

    def rotate(x, heads):
        out = list(x)
        for t in range(tokens):
            for h in range(heads):
                for i in range(rotary // 2):
                    at = t * heads * width + h * width + 2 * i
                    x0, x1 = x[at], x[at + 1]
                    cos0, cos1 = cos[t * cos_w + 2 * i], cos[t * cos_w + 2 * i + 1]
                    sin0, sin1 = sin[t * sin_w + 2 * i], sin[t * sin_w + 2 * i + 1]
                    out[at] = a.op(a.op(x0 * cos0) - a.op(x1 * sin0))
                    out[at + 1] = a.op(a.op(x0 * sin1) + a.op(x1 * cos1))
        return [f32(v) for v in out]

    return case(
        "rotary_emb", "_rotary_kernel",
        "VeriTile.Bench.Repairs.RotaryEmb.Kernels.sourceKernel",
        [(max(heads_q, heads_k) + 3) // 4, (tokens + 15) // 16],
        {"BLOCK_HEAD": 4, "BLOCK_SEQ": 16, "BLOCK_PAIRS": 4},
        ["Q", "K", "Cos", "Sin",
         ["stride_qbs", heads_q * width], ["stride_qh", width], ["stride_qd", 1],
         ["stride_kbs", heads_k * width], ["stride_kh", width], ["stride_kd", 1],
         ["stride_cosbs", cos_w], ["stride_cosd", 1], ["stride_sinbs", sin_w], ["stride_sind", 1],
         ["max_total_len", tokens], ["ROTARY_DIM", rotary], ["HEAD_Q", heads_q],
         ["HEAD_K", heads_k]],
        {"Q": ("fp32", [tokens, heads_q, width], q), "K": ("fp32", [tokens, heads_k, width], k),
         "Cos": ("fp32", [tokens, cos_w], cos), "Sin": ("fp32", [tokens, sin_w], sin)},
        {"Q": ("fp32", [tokens, heads_q, width], rotate(q, heads_q)),
         "K": ("fp32", [tokens, heads_k, width], rotate(k, heads_k))},
        carrier)


def rotary_emb_nopad():
    """`rotary_embedding_kernel` (the `k_cache is None` launch of `rotary_embedding`):
    grid (q heads, cdiv(tokens, BLOCK_TOKENS = 4)); GQA with KV_GROUP_NUM = 2; cos/sin
    tables wider (4) than the pair count (3) and longer (7) than the token count (6)."""
    carrier = "binary64"
    a = Arith(carrier)
    tokens, hq, hk, dim, rows, cols = 6, 4, 2, 6, 7, 4
    half, group = dim // 2, hq // hk
    q = values(tokens * hq * dim, 1)
    k = values(tokens * hk * dim, 2)
    cos = values(rows * cols, 3)
    sin = values(rows * cols, 4)

    def rotate(x, heads):
        out = list(x)
        for t in range(tokens):
            for h in range(heads):
                for j in range(half):
                    first = (t * heads + h) * dim + j
                    c, s = cos[t * cols + j], sin[t * cols + j]
                    x0, x1 = x[first], x[first + half]
                    out[first] = a.op(a.op(x0 * c) - a.op(x1 * s))
                    out[first + half] = a.op(a.op(x0 * s) + a.op(x1 * c))
        return [f32(v) for v in out]

    # Program head h rotates Q head h; heads h % group == 0 also rotate K head h // group,
    # so every K head is rotated exactly once.
    q_out, k_out = rotate(q, hq), rotate(k, hk)
    return case(
        "rotary_emb_nopad", "rotary_embedding_kernel",
        "VeriTile.Bench.Repairs.RotaryEmbNopad.Kernels.uncachedKernel",
        [hq, (tokens + 3) // 4],
        {"Q_HEAD_NUM": hq, "KV_GROUP_NUM": group, "HEAD_DIM": dim, "BLOCK_PAIRS": 4,
         "BLOCK_TOKENS": 4},
        ["q", "k", "cos", "sin", ["q_token_stride", hq * dim], ["q_head_stride", dim],
         ["k_token_stride", hk * dim], ["k_head_stride", dim], ["head_dim_stride", 1],
         ["cos_token_stride", cols], ["cos_stride", 1], ["sin_token_stride", cols],
         ["sin_stride", 1], ["q_total_tokens", tokens]],
        {"q": ("fp32", [tokens, hq, dim], q), "k": ("fp32", [tokens, hk, dim], k),
         "cos": ("fp32", [rows, cols], cos), "sin": ("fp32", [rows, cols], sin)},
        {"q": ("fp32", [tokens, hq, dim], q_out), "k": ("fp32", [tokens, hk, dim], k_out)},
        carrier)


def rotary_transform():
    """`rotary_kernel` as `apply_rotary(x, cos, sin, seqlen_offsets=2, cu_seqlens=[0, 5, 14],
    max_seqlen=9)` launches it: packed (varlen) input, integer offset (scalar-offset form),
    split-half layout. Grid (cdiv(9, BLOCK_M = 8), batch 2, heads 2); batch 0's second
    row block returns early; offset rows at or past seqlen_ro = 10 load cos 1 and sin 0."""
    carrier = "binary64"
    a = Arith(carrier)
    cu, offset, heads, dim, seqlen_ro = [0, 5, 14], 2, 2, 6, 10
    half, total = dim // 2, cu[-1]
    x = values(total * heads * dim, 1)
    cos = values(seqlen_ro * half, 2)
    sin = values(seqlen_ro * half, 3)
    out = [0.0] * len(x)
    for start, end in zip(cu, cu[1:]):
        for m in range(end - start):
            row = m + offset
            for h in range(heads):
                for j in range(half):
                    first = ((start + m) * heads + h) * dim + j
                    c, s = ((cos[row * half + j], sin[row * half + j]) if row < seqlen_ro
                            else (1.0, 0.0))
                    x0, x1 = x[first], x[first + half]
                    out[first] = a.op(a.op(x0 * c) - a.op(x1 * s))
                    out[first + half] = a.op(a.op(x0 * s) + a.op(x1 * c))
    out = [f32(v) for v in out]
    seqlen = 9
    return case(
        "rotary_transform", "rotary_kernel",
        "VeriTile.Bench.Repairs.RotaryTransformTileChecked.originalScalarKernel",
        [(seqlen + 7) // 8, len(cu) - 1, heads],
        {"BLOCK_K": 32, "IS_SEQLEN_OFFSETS_TENSOR": 0, "IS_VARLEN": 1, "INTERLEAVED": 0,
         "CONJUGATE": 0, "BLOCK_M": 8},
        ["OUT", "X", "COS", "SIN", "CU_SEQLENS", ["SEQLEN_OFFSETS", offset], ["seqlen", seqlen],
         ["nheads", heads], ["rotary_dim", dim], ["seqlen_ro", seqlen_ro],
         ["CACHE_KEY_SEQLEN", seqlen // 128], ["stride_out_batch", 0],
         ["stride_out_seqlen", heads * dim], ["stride_out_nheads", dim],
         ["stride_out_headdim", 1], ["stride_x_batch", 0], ["stride_x_seqlen", heads * dim],
         ["stride_x_nheads", dim], ["stride_x_headdim", 1]],
        {"X": ("fp32", [total, heads, dim], x), "COS": ("fp32", [seqlen_ro, half], cos),
         "SIN": ("fp32", [seqlen_ro, half], sin), "CU_SEQLENS": ("int32", [len(cu)], cu)},
        {"OUT": ("fp32", [total, heads, dim], out)},
        carrier)


def rotary_transform_ops():
    """`rotary_kernel` as `apply_rotary(x, cos, sin, seqlen_offsets=tensor([1, 3]),
    cu_seqlens=[0, 3, 10], max_seqlen=7, interleaved=True, conjugate=True)` launches it:
    packed input, tensor offsets, interleaved pairs, conjugated sine. Grid (cdiv(7, BLOCK_M =
    4), batch 2, heads 2); batch 0's second row block returns early; batch 1's last row reads
    coefficient row 9 = seqlen_ro, so it loads cos 1 and sin 0."""
    carrier = "binary64"
    a = Arith(carrier)
    cu, offsets, heads, dim, seqlen_ro = [0, 3, 10], [1, 3], 2, 6, 9
    half, total = dim // 2, cu[-1]
    x = values(total * heads * dim, 1)
    cos = values(seqlen_ro * half, 2)
    sin = values(seqlen_ro * half, 3)
    out = [0.0] * len(x)
    for b, (start, end) in enumerate(zip(cu, cu[1:])):
        for m in range(end - start):
            row = m + offsets[b]
            for h in range(heads):
                base = ((start + m) * heads + h) * dim
                for rk in range(dim):
                    swap = rk + 1 if rk % 2 == 0 else rk - 1
                    c, s = ((cos[row * half + rk // 2], sin[row * half + rk // 2])
                            if row < seqlen_ro else (1.0, 0.0))
                    s = -s  # CONJUGATE
                    x0_cos, x1_sin = a.op(x[base + rk] * c), a.op(x[base + swap] * s)
                    out[base + rk] = a.op(x0_cos - x1_sin if rk % 2 == 0 else x0_cos + x1_sin)
    out = [f32(v) for v in out]
    seqlen = 7
    return case(
        "rotary_transform_ops", "rotary_kernel",
        "VeriTile.Bench.Repairs.RotaryTransformTileChecked.opsOriginalTensorKernel",
        [(seqlen + 3) // 4, len(cu) - 1, heads],
        {"BLOCK_K": 32, "IS_SEQLEN_OFFSETS_TENSOR": 1, "IS_VARLEN": 1, "INTERLEAVED": 1,
         "CONJUGATE": 1, "BLOCK_M": 4},
        ["OUT", "X", "COS", "SIN", "CU_SEQLENS", "SEQLEN_OFFSETS", ["seqlen", seqlen],
         ["rotary_dim", dim], ["seqlen_ro", seqlen_ro], ["stride_out_batch", 0],
         ["stride_out_seqlen", heads * dim], ["stride_out_nheads", dim],
         ["stride_out_headdim", 1], ["stride_x_batch", 0], ["stride_x_seqlen", heads * dim],
         ["stride_x_nheads", dim], ["stride_x_headdim", 1]],
        {"X": ("fp32", [total, heads, dim], x), "COS": ("fp32", [seqlen_ro, half], cos),
         "SIN": ("fp32", [seqlen_ro, half], sin), "CU_SEQLENS": ("int32", [len(cu)], cu),
         "SEQLEN_OFFSETS": ("int32", [len(offsets)], offsets)},
        {"OUT": ("fp32", [total, heads, dim], out)},
        carrier)


def spinning_lock_reduction():
    """The wrapper's two launches of `spinning_lock_kernel` (PHASE 1 producers, then PHASE 2
    reducers) on one sequential schedule. Producers never accumulate, so in each of the nine
    rounds they publish their zero accumulator to P and set their lock to 1; reducers add
    those zero tiles. Every program stores its accumulator to the masked C tile of row block 0."""
    sms, group, m, n, bm, bn = 6, 3, 3, 11, 2, 2
    lanes = bm * bn
    partials = values(sms * lanes, 11)
    output = values(m * n, 12)
    locks = [0] * sms
    out_p, out_c, out_locks = list(partials), list(output), list(locks)
    for pid in range(sms):
        if pid % group:
            out_p[pid * lanes:(pid + 1) * lanes] = [0.0] * lanes
            out_locks[pid] = 1
        for lane in range(lanes):
            row, col = lane // bn, pid * bn + lane % bn
            if row < m and col < n:
                out_c[row * n + col] = 0.0
    return case(
        "spinning_lock_reduction", "spinning_lock_kernel",
        "VeriTile.Bench.Repairs.SpinningLock.reductionSource",
        [sms],
        {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "P_NEG": 0, "C_NEG": 0, "LOCK_NEG": 0},
        ["P", "C", "locks", ["num_sms", sms], ["k", group], ["M", m], ["N", n],
         ["stride_cm", n], ["stride_cn", 1]],
        {"P": ("fp32", [sms * lanes], partials), "C": ("fp32", [m, n], output),
         "locks": ("int32", [sms], locks)},
        {"P": ("fp32", [sms * lanes], out_p), "C": ("fp32", [m, n], out_c),
         "locks": ("int32", [sms], out_locks)},
        "binary64")



def spinning_lock_program(pid, k, sms, m, n, bn, lanes, mem):
    """One program of `spinning_lock_kernel` as a coroutine: each `yield` ends one
    sequentially consistent step (a control decision, one lane load-add, one lane store,
    the barrier, the CAS poll or the lock exchange). Producers (PHASE 1) are the programs
    with pid % k != 0, reducers (PHASE 2) those with pid % k == 0. `mem` holds P, C (as
    binary64 values, rounded to FP32 when written back) and the lock words."""
    acc = [0.0] * lanes  # tl.zeros, kept across all nine rounds
    for _ in range(1, 10):
        yield  # branch on the role
        if pid % k == 0:
            nxt = pid + 1
            while True:
                yield  # loop test
                if not (nxt < pid + k and nxt < sms):
                    break
                while True:
                    ready = mem["locks"][nxt] == 1  # atomic_cas(locks + next_pid, 1, 1)
                    yield
                    if ready:
                        break
                for lane in range(lanes):
                    acc[lane] += mem["P"][nxt * lanes + lane]
                    yield
                yield  # next_pid += 1
                nxt += 1
        else:
            for lane in range(lanes):
                mem["P"][pid * lanes + lane] = acc[lane]
                yield
            yield  # tl.debug_barrier()
            mem["locks"][pid] = 1  # atomic_xchg(locks + pid, 1)
            yield
        for lane in range(lanes):
            row, col = lane // bn, pid * bn + lane % bn
            if row < m and col < n:
                mem["C"][row * n + col] = acc[lane]
            yield
        yield  # end of the round
    yield  # range exhausted


def spinning_lock_schedule(order, partials, output, locks):
    """Run both launches of `spinning_lock_kernel` on one shared memory under the named
    schedule. `round_robin` gives every program one step in turn (pid 0 to 5), interleaving
    producers and reducers. `reducers_first` gives each reducer `budget` steps, then each
    producer, then each reducer again. `budget` bounds one program's steps when no poll
    fails (the Lean entry uses the same bound)."""
    sms, k, m, n, bm, bn = 6, 3, 3, 11, 2, 2
    lanes = bm * bn
    budget = 10 * (8 + (k + 2) * (lanes + 4) + 2 * lanes)
    mem = {"P": list(partials), "C": list(output), "locks": list(locks)}
    programs = {pid: spinning_lock_program(pid, k, sms, m, n, bn, lanes, mem) for pid in range(sms)}
    done = set()

    def step(pid):
        if pid not in done:
            try:
                next(programs[pid])
            except StopIteration:
                done.add(pid)

    reducers = [pid for pid in range(sms) if pid % k == 0]
    producers = [pid for pid in range(sms) if pid % k]
    if order == "round_robin":
        schedule = [pid for _ in range(budget) for pid in range(sms)]
    else:
        schedule = [pid for group in (reducers, producers, reducers)
                    for pid in group for _ in range(budget)]
    for pid in schedule:
        step(pid)
    for pid in range(sms):  # a finished program takes one more step to report it
        step(pid)
    assert done == set(range(sms)), f"{order}: programs did not finish"
    return [f32(v) for v in mem["P"]], [f32(v) for v in mem["C"]], mem["locks"]


def spinning_lock_schedules():
    """Two schedules that drop the wrapper's same-stream order between the PHASE 1 and
    PHASE 2 launches, so producers and reducers interleave. Input classes:
    `boundary` is the task's fixture (no lock ready, so every reducer waits for its
    producers and reads their zero tiles: the result equals the sequential one);
    `special` starts with stale ready locks 1, 2 and 4 over nonzero P tiles. That state is
    outside the wrapper's input guard (a ready lock must name a +0 tile) and is the only
    way a reducer can read nonzero partials, since producers publish their zero accumulator;
    reducers then add those values in binary64 across the nine rounds."""
    sms, group, m, n, bm, bn = 6, 3, 3, 11, 2, 2
    lanes = bm * bn
    partials = values(sms * lanes, 11)
    output = values(m * n, 12)
    fresh = [0] * sms
    stale = [0, 1, 1, 0, 1, 0]
    files = {}
    for order in ("round_robin", "reducers_first"):
        classes = []
        for cls, locks in (("boundary", fresh), ("special", stale)):
            out_p, out_c, out_locks = spinning_lock_schedule(order, partials, output, locks)
            classes.append((cls,
                            {"P": ("fp32", [sms * lanes], partials), "C": ("fp32", [m, n], output),
                             "locks": ("int32", [sms], locks)},
                            {"P": ("fp32", [sms * lanes], out_p), "C": ("fp32", [m, n], out_c),
                             "locks": ("int32", [sms], out_locks)}))
        (_, inputs, outputs), *rest = classes
        files |= case(
            "spinning_lock_reduction", "spinning_lock_kernel",
            "VeriTile.Bench.Repairs.SpinningLock.reductionSource",
            [sms],
            {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "P_NEG": 0, "C_NEG": 0, "LOCK_NEG": 0},
            ["P", "C", "locks", ["num_sms", sms], ["k", group], ["M", m], ["N", n],
             ["stride_cm", n], ["stride_cn", 1]],
            inputs, outputs, "binary64", name=f"spinning_lock_reduction_{order}", classes=rest)
    return files


def f16(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def streamk_matmul():
    """The host `matmul._call` with two_tiles = True and 4 stream-K programs on
    M, N, K = 10, 9, 40 and BLK_M, BLK_N, BLK_K = 4, 4, 16 (GROUP_M = 8): 9 tiles of 3
    K-iterations, 5 of them stream-K tiles and 4 blocking tiles. The three launches run in
    host order (`first_wave`, `reduce_streamk`, `full_tiles`), each program to completion in
    ascending order. Programs 0 and 1 end in a nonterminal chunk, so tiles 1 and 2 receive a
    partial tile through `tl.atomic_add`. binary64 carrier: `acc += tl.dot(a, b)` adds the
    K-ascending binary64 dot; each store to C or partials rounds once to FP32; `full_tiles`
    rounds its accumulator to FP16 before the store."""
    M, N, K = 10, 9, 40
    BM, BN, BK, GROUP_M = 4, 4, 16, 8
    programs = 4
    a = values(M * K, 61)
    b = values(K * N, 62)
    c = values(M * N, 63)
    partials = values(programs * BM * BN, 64)
    a_in, c_in, p_in = list(a), list(c), list(partials)

    # host plan (matmul._call)
    cdiv = lambda x, y: (x + y - 1) // y
    blocks_m, blocks_n, iters = cdiv(M, BM), cdiv(N, BN), cdiv(K, BK)
    tiles = blocks_m * blocks_n
    stream_tiles = tiles % programs
    if tiles - stream_tiles > programs:  # two_tiles
        stream_tiles += programs
    full_iters, partial_iters = divmod(stream_tiles * iters, programs)

    def tile_origin(tile):  # swizzle_tile
        width = GROUP_M * blocks_n
        group = tile // width
        size = min(blocks_m - group * GROUP_M, GROUP_M)
        return (group * GROUP_M + tile % size) * BM, ((tile % width) // size) * BN

    def chunk(tile, lo, hi):
        r0, c0 = tile_origin(tile)
        acc = [[0.0] * BN for _ in range(BM)]
        for it in range(lo, hi):
            for i in range(BM):
                for j in range(BN):
                    dot = 0.0
                    for x in range(BK):
                        kk = (it % iters) * BK + x
                        av = a[(r0 + i) * K + kk] if r0 + i < M and kk < K else 0.0
                        bv = b[kk * N + c0 + j] if kk < K and c0 + j < N else 0.0
                        dot += av * bv
                    acc[i][j] += dot
        return r0, c0, acc

    def store_c(r0, c0, acc, cast=f32):
        for i in range(BM):
            for j in range(BN):
                if r0 + i < M and c0 + j < N:
                    c[(r0 + i) * N + c0 + j] = f32(cast(acc[i][j]))

    edge = lambda pid: pid * full_iters + min(pid, partial_iters)
    for pid in range(programs):  # first_wave
        start, last = edge(pid), edge(pid + 1)
        while start < last:
            end = min(start + iters - start % iters, last)
            r0, c0, acc = chunk(start // iters, start, end)
            if end % iters == 0:
                store_c(r0, c0, acc)
            else:
                partials[pid * BM * BN:(pid + 1) * BM * BN] = [f32(v) for row in acc for v in row]
            start = end
    for tile in range(stream_tiles):  # reduce_streamk
        r0, c0 = tile_origin(tile)
        for pid in range(programs):
            begin, end = edge(pid), edge(pid + 1)
            if begin < end and end % iters and end // iters == tile:
                for i in range(BM):
                    for j in range(BN):
                        if r0 + i < M and c0 + j < N:
                            at = (r0 + i) * N + c0 + j
                            c[at] = f32(c[at] + partials[pid * BM * BN + i * BN + j])
    for pid in range(tiles - stream_tiles):  # full_tiles
        r0, c0, acc = chunk(pid + stream_tiles, 0, iters)
        store_c(r0, c0, acc, f16)
    assert a == a_in
    return case(
        "streamk_matmul", "first_wave",
        "VeriTile.Bench.Repairs.StreamK.TileChecked.first_waveSource",
        [programs],
        {"BLOCK_M": BM, "BLOCK_N": BN, "BLOCK_K": BK, "GROUP_M": GROUP_M},
        ["A", "B", "C", ["M", M], ["N", N], ["K", K], "partials", ["stride_am", K],
         ["stride_ak", 1], ["stride_bk", N], ["stride_bn", 1], ["stride_cm", N], ["stride_cn", 1],
         ["total_full_tiles_streamk", full_iters], ["total_partial_tiles_streamk", partial_iters],
         ["iters_per_tile", iters]],
        {"A": ("fp32", [M, K], a), "B": ("fp32", [K, N], b), "C": ("fp32", [M, N], c_in),
         "partials": ("fp32", [programs, BM, BN], p_in)},
        {"C": ("fp32", [M, N], c), "partials": ("fp32", [programs, BM, BN], partials)},
        "binary64")

TASKS = [chunk_bwd_dqkg, chunk_delta_fwd, chunk_gate_recurrence, chunk_gated_attention, chunk_gla_fwd, chunk_gla_simple, chunk_linear_attn, chunk_retention, chunk_retention_ops, diag_ssm_triton, fast_rope_embedding, fused_recurrent_delta, fused_recurrent_hgrn, fused_recurrent_retention, fused_rotary_embedding, fused_rwkv6_kernel, rbe_triton_transform, rope_backward_transform, rope_embedding, rope_transform, rotary_emb, rotary_emb_nopad, rotary_transform, rotary_transform_ops, spinning_lock_reduction,
         spinning_lock_schedules, streamk_matmul]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    fixtures = {}
    for task in TASKS:
        fixtures |= task()
    for task in ("chunk_linear_attn", "chunk_retention", "chunk_retention_ops"):
        fixtures |= chunk_secondaries(task)
    fixtures |= gla_secondaries()
    fixtures |= rotary_cached()
    fixtures |= gated_history()
    for delta in (False, True):
        fixtures |= recurrent_backward(delta)
    fixtures |= fused_recurrent_hgrn(backward=True)
    for pair in ((False, True), (True, False), (True, True)):
        fixtures |= diag_ssm_secondary(*pair)
    for launch in (rope_embedding, fast_rope_embedding, rope_transform):
        fixtures |= launch(backward=True)
    fixtures |= rope_backward_transform(backward=False)
    for path, expected in fixtures.items():
        if check:
            if not path.is_file() or path.read_bytes() != expected:
                parser.exit(1, f"stale fixture: {path.relative_to(ROOT)}\n")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(expected)
    if check:
        stray = ({p for p in HERE.glob("*.tensor")} | set(SPECS.glob("*.json"))
                 | set(SPECS.glob("schedules/*.json")))
        if extra := sorted(str(p.relative_to(ROOT)) for p in stray - fixtures.keys()):
            parser.exit(1, f"fixtures not produced by the generator: {extra}\n")


if __name__ == "__main__":
    main()
