"""Generate C1 launch specs and tensor fixtures from independent CPU formulas.

Each reference transcribes the selected kernel's arithmetic order in Python.
`R` is the carrier's rounding: `f32` after every FP32 operation for
`source-rounded`, the identity (binary64 arithmetic) for `binary64`. Results
are stored as FP32, BF16 or FP16, with a single rounding on binary64 output.

The binary64 carrier treats FP16/BF16 casts as exact, so the `flash_attn`,
`triton_attention`, `attention_fwd_triton2`, `attn_fwd_triton` and
`mixed_sparse_attention` fixtures do not reproduce GPU FP16 rounding. A BF16
output rounds once to BF16. FP16 output uses direct binary64 RNE (struct "e").

Needs Python 3.11 or later (`math.exp2`).
"""

import argparse
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
# File-interface launches without a seq-full-001 GPU reference.
EXTRA_TASKS = {
    "attention_forward_triton",
    "attention_kernel",
    "attention_kernel_aligned",
    "attention_llama",
    "attn_fwd_causal",
}
sys.path.insert(0, str(ROOT))
from scripts.interp.tensorfile import Tensor

NEG_INF = float("-inf")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def exact(value):
    return value


def bf16_bits(value):
    """Round a finite normal binary64 value (or a signed zero) to BF16, ties to even."""
    sign = int(math.copysign(1, value) < 0) << 15
    if not value:
        return sign
    mantissa, exponent = math.frexp(abs(value))
    assert -125 <= exponent <= 128
    return sign | (((exponent + 125) << 7) + round(mantissa * 256))


def case(task, function, declaration, grid, constants, args, inputs, outputs, carrier, source_task=None):
    """`args` items: "param" (a buffer of that name), "param=buffer", or (param, value)."""
    source_task = source_task or task
    files = {}

    def files_for(ports, role):
        descriptors = {}
        for port, (dtype, shape, values) in ports.items():
            assert len(values) == math.prod(shape), (task, port)
            path = HERE / f"{task}-{role}-{port}.tensor"
            if dtype == "bf16":
                payload = struct.pack(f"<{len(values)}H", *map(bf16_bits, values))
            else:
                code = {"fp16": "e", "fp32": "f", "int32": "i", "int64": "q"}[dtype]
                payload = struct.pack(f"<{len(values)}{code}", *values)
            files[path] = Tensor(dtype, tuple(shape), payload).to_bytes()
            descriptors[port] = {"dtype": dtype, "shape": shape,
                                 "file": path.relative_to(ROOT).as_posix()}
        return descriptors

    input_desc = files_for(inputs, "in")
    output_desc = files_for(outputs, "out")

    def argument(arg):
        if isinstance(arg, str):
            parameter, _, buffer = arg.partition("=")
            return {"parameter": parameter, "buffer": buffer or parameter}
        return {"parameter": arg[0], "value": arg[1]}

    spec = {
        "version": 1,
        "kernel": {
            "name": task,
            "lean": f"VeriTile.Bench.Repairs.{declaration}",
            "source": f"bench/tritonbench_g/{source_task}/{source_task}.py::{function}",
        },
        "grid": grid,
        "launch": {"carrier": carrier},
        "constexpr": constants,
        "arguments": [argument(arg) for arg in args],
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
    files[ROOT / f"experiments/interp_gpu/{group}/C1/{task}.json"] = (
        json.dumps(spec, indent=2) + "\n").encode()
    return files


def fp32(shape, values):
    return ("fp32", shape, values)


def int32(shape, values):
    return ("int32", shape, values)


def bf16(shape, values):
    return ("bf16", shape, values)


def flash_decode_stage2(task, function, declaration, head_dim, carrier):
    """Merge per-block (value, log-sum-exp) summaries with a running maximum."""
    R = f32 if carrier == "source-rounded" else exact
    batch, heads, capacity, block_seq, block_d = 2, 2, 3, 2, 4
    lengths = [3, 6]  # 2 and 3 active blocks; batch 0 must not read its third block
    mid = [f32(((3 * i) % 11 - 5) / 4) for i in range(batch * heads * capacity * head_dim)]
    lse = [f32(((5 * i) % 7 - 3) / 2) for i in range(batch * heads * capacity)]
    for h in range(heads):  # a poisoned inactive block changes the result if it is read
        lse[(0 * heads + h) * capacity + 2] = 50.0
    out = []
    for b in range(batch):
        blocks = (lengths[b] + block_seq - 1) // block_seq
        for h in range(heads):
            acc, total, peak = [0.0] * head_dim, 0.0, NEG_INF
            for n in range(blocks):
                values = mid[((b * heads + h) * capacity + n) * head_dim:][:head_dim]
                logic = lse[(b * heads + h) * capacity + n]
                new_peak = R(max(logic, peak))
                old_scale = R(math.exp(R(peak - new_peak)))
                acc = [R(a * old_scale) for a in acc]
                weight = R(math.exp(R(logic - new_peak)))
                acc = [R(a + R(weight * v)) for a, v in zip(acc, values)]
                total = R(R(total * old_scale) + weight)
                peak = new_peak
            out.extend(R(a / total) for a in acc)
    strides = [heads * capacity * head_dim, capacity * head_dim, head_dim, 1,
               heads * capacity, capacity, 1, heads * head_dim, head_dim, 1]
    names = ["stride_mid_ob", "stride_mid_oh", "stride_mid_os", "stride_mid_od",
             "stride_mid_o_eb", "stride_mid_o_eh", "stride_mid_o_es",
             "stride_obs", "stride_oh", "stride_od"]
    output = "Out" if head_dim != block_d else "O"
    extra = [("head_dim", head_dim)] if head_dim != block_d else []
    return case(task, function, declaration, [batch, heads],
                {"BLOCK_SEQ": block_seq, "BLOCK_DMODEL": block_d},
                ["B_Seqlen=L", "Mid_O=M", "Mid_O_LogExpSum=E", f"{output}=O",
                 *zip(names, strides), *extra],
                {"L": int32([batch], lengths),
                 "M": fp32([batch, heads, capacity, head_dim], mid),
                 "E": fp32([batch, heads, capacity], lse)},
                {"O": fp32([batch, heads, head_dim], out)}, carrier)


def values(count, scale, step=3, modulus=11):
    """Small exactly representable FP32 values with mixed signs."""
    return [((step * i) % modulus - modulus // 2) / scale for i in range(count)]


def lane_sum(R, terms):
    """`tl.sum` over one axis: lanes accumulate in ascending order from zero."""
    total = 0.0
    for term in terms:
        total = R(total + term)
    return total


def token_attn_llama2(carrier):
    """Scaled dot products of each query with its gathered key tokens."""
    R = f32 if carrier == "source-rounded" else exact
    batch, heads, dim, block_n, max_len, tokens = 2, 2, 4, 4, 6, 10
    lengths, starts = [6, 3], [0, 6]
    q = values(batch * heads * dim, 4)
    k = values(tokens * dim, 8, 5, 13)
    # Left-padded token tables; batch 1 uses only its last three columns.
    loc = [9, 2, 7, 0, 5, 3, 8, 8, 8, 4, 1, 6]
    att = [None] * (heads * 9)
    for b in range(batch):
        for h in range(heads):
            for n in range(lengths[b]):
                token = loc[b * max_len + max_len - lengths[b] + n]
                dot = lane_sum(R, [R(q[(b * heads + h) * dim + d] * k[token * dim + d])
                                   for d in range(dim)])
                att[h * 9 + starts[b] + n] = R(dot * 0.5)
    return case("token_attn_llama2", "_fwd_kernel_token_att1",
                "TokenAttnLlama2.FPValue.typedKernel", [batch, heads, 2],
                {"BLOCK_DMODEL": dim, "BLOCK_N": block_n},
                ["Q", "K", ("sm_scale", 0.5), "B_Loc", "B_Start_Loc", "B_Seqlen",
                 ("max_input_len", max_len), "Att_Out", ("stride_b_loc_b", max_len),
                 ("stride_b_loc_s", 1), ("stride_qbs", heads * dim), ("stride_qh", dim),
                 ("stride_qd", 1), ("stride_kbs", dim), ("stride_kh", dim), ("stride_kd", 1),
                 ("att_stride_h", 9), ("att_stride_bs", 1), ("kv_group_num", 2)],
                {"Q": fp32([batch, heads, dim], q), "K": fp32([tokens, 1, dim], k),
                 "B_Loc": int32([batch, max_len], loc), "B_Start_Loc": int32([batch], starts),
                 "B_Seqlen": int32([batch], lengths)},
                {"Att_Out": fp32([heads, 9], att)}, carrier)


def gather_reduce(R, prob_row, prob_start, value_rows, first, length, count, block_n, dim):
    """Blocked `acc += sum(p[:, None] * v, 0)` over `count` probabilities."""
    acc = [0.0] * dim
    for start in range(0, count, block_n):
        terms = [[0.0] * block_n for _ in range(dim)]
        for lane in range(block_n):
            n = start + lane
            p = prob_row[prob_start + n] if n < count else 0.0
            v = value_rows(first + n) if first + n < length else [0.0] * dim
            for d in range(dim):
                terms[d][lane] = R(p * v[d])
        acc = [R(a + lane_sum(R, terms[d])) for d, a in enumerate(acc)]
    return acc


def token_attn_v(task, window, carrier):
    """Probability-weighted sums of gathered value rows (reduce-V stage)."""
    R = f32 if carrier == "source-rounded" else exact
    batch, heads, dim, block_n, tokens = 2, 2, 4, 2, 8
    v = values(tokens * dim, 8, 5, 13)
    request = [1, 0]
    if window is None:
        lengths, starts, width, prob_width = [3, 4], [0, 3], 5, 7
        table = [6, 1, 3, 0, 5, 2, 7, 4, 5, 3]
        firsts, counts = [0, 0], lengths
    else:
        lengths, width, prob_width = [5, 2], 6, 5
        table = [3, 6, 1, 7, 2, 0, 5, 0, 4, 2, 6, 1]
        firsts = [max(n - window, 0) for n in lengths]
        counts = [min(n, window) for n in lengths]
        starts = [0, counts[0]]
    prob = values(heads * prob_width, 16, 7, 17)
    out = []
    for b in range(batch):
        row = table[request[b] * width:][:width]
        for h in range(heads):
            out.extend(gather_reduce(
                R, prob[h * prob_width:][:prob_width], starts[b],
                lambda n: v[row[n] * dim:][:dim], firsts[b], lengths[b], counts[b], block_n, dim))
    prefix = ["Prob", "V", "Out", "Req_to_tokens", "B_req_idx", "B_Start_Loc", "B_Seqlen"]
    inputs = {"Prob": fp32([heads, prob_width], prob), "V": fp32([tokens, 1, dim], v),
              "Req_to_tokens": int32([batch, width], table), "B_req_idx": int32([batch], request)}
    if window is None:
        args = [*prefix, ("stride_b_req_idx", 1), ("stride_b_start_loc", 1), ("stride_b_seq_len", 1)]
        inputs |= {"B_Start_Loc": int32([batch], starts), "B_Seqlen": int32([batch], lengths)}
        declaration = "TokenAttnReduceV.sourceKernel"
    else:
        args = [*prefix, "B_Att_Start_Loc", "B_Att_Seqlen", ("stride_b_req_idx", 1),
                ("stride_b_seq_len", 1), ("stride_b_att_start", 1), ("stride_b_att_len", 1)]
        # The kernel never reads B_Start_Loc in this task; its values are arbitrary.
        inputs |= {"B_Start_Loc": int32([batch], [7, 7]), "B_Seqlen": int32([batch], lengths),
                   "B_Att_Start_Loc": int32([batch], starts), "B_Att_Seqlen": int32([batch], counts)}
        declaration = "TokenAttnMistral.sourceKernel"
    args += [("stride_req_to_tokens_b", width), ("stride_req_to_tokens_s", 1),
             ("stride_ph", prob_width), ("stride_pbs", 1), ("stride_vbs", dim), ("stride_vh", dim),
             ("stride_vd", 1), ("stride_obs", heads * dim), ("stride_oh", dim), ("stride_od", 1),
             ("kv_group_num", 2)]
    if window is not None:
        args.append(("sliding_window", window))
    return case(task, "_fwd_kernel_token_att2", declaration, [batch, heads],
                {"BLOCK_DMODEL": dim, "BLOCK_N": block_n}, args, inputs,
                {"Out": fp32([batch, heads, dim], out)}, carrier)


def softmax_reducev(carrier):
    """Online softmax of each head's logits, applied to the gathered value rows."""
    R = f32 if carrier == "source-rounded" else exact
    batch, heads, dim, block_n, max_len, tokens = 2, 2, 4, 2, 5, 9
    lengths, starts = [5, 3], [0, 5]
    logics = values(heads * 8, 2, 5, 13)
    v = values(tokens * heads * dim, 8, 7, 17)
    loc = [8, 1, 4, 6, 0, 2, 2, 7, 3, 5]
    out = []
    for b in range(batch):
        for h in range(heads):
            peak, total, acc = NEG_INF, 0.0, [0.0] * dim
            for start in range(0, lengths[b], block_n):
                lanes = [start + j for j in range(block_n)]
                valid = [n < lengths[b] for n in lanes]
                qk = [logics[h * 8 + starts[b] + n] if ok else NEG_INF for n, ok in zip(lanes, valid)]
                rows = [loc[b * max_len + max_len - lengths[b] + n] if ok else 0
                        for n, ok in zip(lanes, valid)]
                new_peak = max(max(qk), peak, -3.4028234663852886e38)
                old_scale = R(math.exp(R(peak - new_peak)))
                p = [R(math.exp(R(x - new_peak))) for x in qk]
                total = R(R(total * old_scale) + lane_sum(R, p))
                vals = [v[(row * heads + h) * dim:][:dim] if ok else [0.0] * dim
                        for row, ok in zip(rows, valid)]
                acc = [R(R(a * old_scale) + lane_sum(R, [R(pj * vj[d]) for pj, vj in zip(p, vals)]))
                       for d, a in enumerate(acc)]
                peak = new_peak
            out.extend(R(a / total) for a in acc)
    return case("softmax_reducev", "_fwd_kernel", "SoftmaxReduceVNegInfChecked.FPValue.typedKernel",
                [batch, heads], {"BLOCK_DMODEL": dim, "BLOCK_N": block_n},
                ["Logics", "V", "Out", "B_Loc", "B_Start_Loc", "B_Seqlen", ("max_input_len", max_len),
                 ("stride_logic_h", 8), ("stride_logic_bs", 1), ("stride_vbs", heads * dim),
                 ("stride_vh", dim), ("stride_vd", 1), ("stride_obs", heads * dim), ("stride_oh", dim),
                 ("stride_od", 1), ("stride_b_loc_b", max_len), ("stride_b_loc_s", 1),
                 ("other_kv_index", 0)],
                {"Logics": fp32([heads, 8], logics), "V": fp32([tokens, heads, dim], v),
                 "B_Loc": int32([batch, max_len], loc), "B_Start_Loc": int32([batch], starts),
                 "B_Seqlen": int32([batch], lengths)},
                {"Out": fp32([batch, heads, dim], out)}, carrier)


# The attention kernels below use `tl.dot`, which only the binary64 carrier
# implements, so their references compute in binary64.

def dot(a, b, seed=None):
    """`tl.dot`: each output accumulates its products in ascending order from `seed` (or zero)."""
    rows, inner, cols = len(a), len(b), len(b[0])
    out = []
    for i in range(rows):
        row = []
        for j in range(cols):
            total = 0.0 if seed is None else seed[i][j]
            for k in range(inner):
                total = total + a[i][k] * b[k][j]
            row.append(total)
        out.append(row)
    return out


def transpose(rows):
    return [list(column) for column in zip(*rows)]


def total(values):
    return lane_sum(exact, values)


def rescaled_block(state, qk, v, keep=None, sentinel=None, floor=None):
    """One block of the `beta / l_i_new` online softmax; `acc += dot(p, v)`."""
    m, l, acc = state
    p_rows = []
    for i, row in enumerate(qk):
        m_ij = max(row)
        if sentinel is not None and m_ij == sentinel:
            m_ij = 0.0
        p = [math.exp(x - m_ij) for x in row]
        l_ij = total(p)
        m_new = max(m[i], m_ij)
        alpha = math.exp(m[i] - m_new)
        beta = math.exp(m_ij - m_new)
        l_new = alpha * l[i] + beta * l_ij
        if floor is not None and l_new == 0.0:
            l_new = floor
        p_scale = beta / l_new
        p_rows.append([x * p_scale for x in p])
        acc_scale = l[i] / l_new * alpha
        if keep is not None and not keep[i]:
            acc_scale = 1.0
        acc[i] = [a * acc_scale for a in acc[i]]
        m[i], l[i] = m_new, l_new
    pv = dot(p_rows, v)
    for i in range(len(acc)):
        acc[i] = [a + b for a, b in zip(acc[i], pv[i])]


def exp2_block(state, qk, v):
    """One block of the base-2 online softmax with `acc = tl.dot(p, v, acc)`."""
    m, l, acc = state
    p_rows = []
    for i, row in enumerate(qk):
        m_ij = max(m[i], max(row))
        p = [math.exp2(x - m_ij) for x in row]
        alpha = math.exp2(m[i] - m_ij)
        l[i] = l[i] * alpha + total(p)
        acc[i] = [a * alpha for a in acc[i]]
        m[i] = m_ij
        p_rows.append(p)
    acc[:] = dot(p_rows, v, acc)


def fresh(rows, dim):
    return [NEG_INF] * rows, [0.0] * rows, [[0.0] * dim for _ in range(rows)]


def context_attention(task, carrier):
    """Causal prefill attention over each sequence (and its cached prefix)."""
    assert carrier == "binary64"
    batch, heads, block_m, block_n, block_d, scale = 2, 2, 2, 2, 4, 0.5
    kv_heads = 1 if task != "context_attn_nopad" else heads
    group = heads // kv_heads
    head_dim = 3 if task == "context_attn_bloom" else 4
    cache = [1, 0] if task in ("context_attn_bloom", "context_attn_fwd", "context_attn_llama") else [0, 0]
    totals = {"context_attn_nopad": [3, 4], "context_attn_bloom": [4, 3], "context_attn_fwd": [4, 2],
              "context_attn_llama": [4, 2], "context_attn_mistral": [4, 3]}[task]
    lengths = [n - c for n, c in zip(totals, cache)]
    starts = [0, lengths[0]]
    tokens = sum(lengths)
    request, width = [1, 0], 5
    table = [6, 1, 3, 4, 0, 5, 2, 7, 0, 3]
    cache_tokens = {"context_attn_nopad": tokens, "context_attn_mistral": tokens,
                    "context_attn_bloom": 8, "context_attn_llama": 8, "context_attn_fwd": 5}[task]
    window = 2
    q = values(tokens * heads * head_dim, 4)
    k_store = values((batch if task == "context_attn_fwd" else 1) * cache_tokens * kv_heads * head_dim, 4, 5, 13)
    v_store = values(len(k_store), 8, 7, 17)

    def kv(store, b, position, kv_head, d):
        if task == "context_attn_fwd":  # [batch, kv_heads, positions, dim]
            return store[((b * kv_heads + kv_head) * cache_tokens + position) * head_dim + d]
        if task in ("context_attn_bloom", "context_attn_llama"):
            position = table[request[b] * width + position]
        else:
            position += starts[b]
        return store[(position * kv_heads + kv_head) * head_dim + d]

    out = [None] * (tokens * heads * head_dim)
    blocks = 2
    for b in range(batch):
        for h in range(heads):
            kv_head = h // group
            for start_m in range(blocks):
                rows = [start_m * block_m + r for r in range(block_m)]
                qt = [[q[((starts[b] + i) * heads + h) * head_dim + d]
                       if i < lengths[b] and d < head_dim else 0.0 for d in range(block_d)] for i in rows]
                state = fresh(block_m, block_d)
                if task in ("context_attn_nopad", "context_attn_mistral"):
                    end, limit = (start_m + 1) * block_m, lengths[b]
                elif task == "context_attn_bloom":
                    end = min((start_m + 1) * block_m + cache[b], lengths[b] + cache[b])
                    limit = end
                else:
                    end = min(start_m * block_m + block_m + cache[b], lengths[b] + cache[b])
                    limit = end
                if start_m * block_m >= lengths[b]:
                    end = 0
                for start_n in range(0, end, block_n):
                    keys = [start_n + n for n in range(block_n)]
                    kt = transpose([[kv(k_store, b, j, kv_head, d) if j < limit and d < head_dim else 0.0
                                     for d in range(block_d)] for j in keys])
                    vt = [[kv(v_store, b, j, kv_head, d) if j < limit and d < head_dim else 0.0
                           for d in range(block_d)] for j in keys]
                    raw = dot(qt, kt)
                    if task in ("context_attn_fwd", "context_attn_llama"):
                        qk = [[x * scale if i + cache[b] >= j else -100000000.0 for x, j in zip(row, keys)]
                              for row, i in zip(raw, rows)]
                        exp2_block(state, qk, vt)
                        continue
                    qk = [[(0.0 + x) * scale for x in row] for row in raw]
                    if task == "context_attn_nopad":
                        qk = [[x if i >= j else NEG_INF for x, j in zip(row, keys)] for row, i in zip(qk, rows)]
                        rescaled_block(state, qk, vt)
                    elif task == "context_attn_bloom":
                        qk = [[x if i + cache[b] >= j else -100000000.0 for x, j in zip(row, keys)]
                              for row, i in zip(qk, rows)]
                        rescaled_block(state, qk, vt, keep=[i + cache[b] >= start_n for i in rows])
                    else:
                        qk = [[x if i >= j and i - j < window else -1000000000.0 for x, j in zip(row, keys)]
                              for row, i in zip(qk, rows)]
                        rescaled_block(state, qk, vt, sentinel=-1000000000.0, floor=1e-09)
                m, l, acc = state
                for r, i in enumerate(rows):
                    if i < lengths[b]:
                        for d in range(head_dim):
                            value = acc[r][d]
                            if task in ("context_attn_fwd", "context_attn_llama"):
                                value = value / l[r]
                            out[((starts[b] + i) * heads + h) * head_dim + d] = value
    q_strides = [("stride_qbs", heads * head_dim), ("stride_qh", head_dim), ("stride_qd", 1)]
    o_strides = [("stride_obs", heads * head_dim), ("stride_oh", head_dim), ("stride_od", 1)]
    if task == "context_attn_fwd":
        kv_shape = [batch, kv_heads, cache_tokens, head_dim]
        kv_strides = [(f"stride_{x}{a}", n) for x in "kv" for a, n in
                      (("b", kv_heads * cache_tokens * head_dim), ("h", cache_tokens * head_dim),
                       ("s", head_dim), ("d", 1))]
    else:
        kv_shape = [cache_tokens, kv_heads, head_dim]
        kv_strides = [(f"stride_{x}{a}", n) for x in "kv" for a, n in
                      (("bs", kv_heads * head_dim), ("h", head_dim), ("d", 1))]
    strides = q_strides + kv_strides + o_strides
    tensors = {"Q": fp32([tokens, heads, head_dim], q), "K": fp32(kv_shape, k_store),
               "V": fp32(kv_shape, v_store), "B_Start_Loc": int32([batch], starts),
               "B_Seqlen": int32([batch], totals)}
    table_inputs = {"Req_to_tokens": int32([batch, width], table), "B_req_idx": int32([batch], request)}
    table_strides = [("stride_req_to_tokens_b", width), ("stride_req_to_tokens_s", 1)]
    cache_input = {"b_prompt_cache_len": int32([batch], cache)}
    grid = [batch, heads, blocks]
    if task == "context_attn_nopad":
        function, declaration = "_fwd_kernel", "ContextAttnNopad.originalKernel"
        args = ["Q", "K", "V", ("sm_scale", scale), "B_Start_Loc", "B_Seqlen", "Out", *strides]
        constants = {"BLOCK_M": block_m, "BLOCK_DMODEL": block_d, "BLOCK_N": block_n}
    elif task == "context_attn_mistral":
        function, declaration = "_fwd_kernel_repaired", "ContextAttnMistralKernel.originalKernel"
        args = ["Q", "K", "V", ("sm_scale", scale), "B_Start_Loc", "B_Seqlen", "Out", *strides,
                ("kv_group_num", group), ("sliding_window", window)]
        constants = {"BLOCK_M": block_m, "BLOCK_DMODEL": block_d, "BLOCK_N": block_n}
    elif task == "context_attn_bloom":
        function, declaration = "_fwd_kernel", "ContextAttnBloomSource.originalKernel"
        args = ["Q", "K", "V", ("sm_scale", scale), "B_Start_Loc", "B_Seqlen", "Out", "Req_to_tokens",
                "B_req_idx", *strides, *table_strides, ("kv_group_num", group), "b_prompt_cache_len"]
        constants = {"head_dim": head_dim, "BLOCK_M": block_m, "BLOCK_DMODEL": block_d, "BLOCK_N": block_n}
        tensors |= table_inputs | cache_input
    elif task == "context_attn_llama":
        function, declaration = "_fwd_kernel", "ContextAttnLlama.originalKernel"
        args = ["Q", "K", "V", ("sm_scale", scale), "Out", "B_Start_Loc", "B_Seqlen", "Req_to_tokens",
                "B_req_idx", *strides, *table_strides, ("kv_group_num", group), "b_prompt_cache_len"]
        constants = {"H": heads, "BLOCK_DMODEL": block_d, "BLOCK_M": block_m, "BLOCK_N": block_n}
        tensors |= table_inputs | cache_input
        grid = [blocks, batch * heads, 1]
    else:
        function, declaration = "_fwd_kernel_int8kv", "ContextAttnFwd.originalKernel"
        args = ["Q", "K", "V", ("sm_scale", scale), "Out", "B_Start_Loc", "B_Seqlen", "b_prompt_cache_len",
                *strides, ("kv_group_num", group)]
        constants = {"H": heads, "BLOCK_DMODEL": block_d, "BLOCK_M": block_m, "BLOCK_N": block_n}
        tensors |= cache_input
        grid = [blocks, batch * heads, 1]
    assert None not in out, task
    return case(task, function, declaration, grid, constants, args, tensors,
                {"Out": fp32([tokens, heads, head_dim], out)}, carrier)


def attention_fwd_triton1(carrier):
    """Chunked linear attention: intra-chunk (q k^T) v plus the running k^T v history."""
    assert carrier == "binary64"
    bh, length, bt, bd, chunks, scale = 2, 3, 2, 2, 2, 0.5
    q, k, v = values(bh * length * bd, 4), values(bh * length * bd, 4, 5, 13), values(bh * length * bd, 8, 7, 17)
    o, h = [None] * (bh * length * bd), [None] * (bh * chunks * bd * bd)

    def tile(x, b, i):
        return [[x[(b * length + t) * bd + d] if t < length else 0.0 for d in range(bd)]
                for t in range(i * bt, i * bt + bt)]

    for b in range(bh):
        hist = [[0.0] * bd for _ in range(bd)]
        for i in range(chunks):
            for r in range(bd):
                for c in range(bd):
                    h[((b * chunks + i) * bd + r) * bd + c] = hist[r][c]
            bq = [[x * scale for x in row] for row in tile(q, b, i)]
            bk = transpose(tile(k, b, i))
            bv = tile(v, b, i)
            bo = dot(dot(bq, bk), bv)
            if i == 0:
                hist = dot(bk, bv)
            else:
                extra = dot(bq, hist)
                bo = [[x + y for x, y in zip(r1, r2)] for r1, r2 in zip(bo, extra)]
                update = dot(bk, bv)
                hist = [[x + y for x, y in zip(r1, r2)] for r1, r2 in zip(hist, update)]
            for r, t in enumerate(range(i * bt, i * bt + bt)):
                if t < length:
                    o[(b * length + t) * bd:(b * length + t + 1) * bd] = bo[r]
    return case("attention_fwd_triton1", "attention_fwd_kernel",
                "AttentionFwdTriton1TileChecked.runtimeKernel", [bh],
                {"BT": bt, "BD": bd, "NT": chunks, "STORE": 1, "IFCOND": 1},
                ["q", "k", "v", "h", "o", ("s_qh", length * bd), ("s_qt", bd), ("s_qd", 1),
                 ("s_hh", chunks * bd * bd), ("s_ht", bd), ("T", length), ("scale", scale)],
                {"q": fp32([bh, length, bd], q), "k": fp32([bh, length, bd], k),
                 "v": fp32([bh, length, bd], v)},
                {"h": fp32([bh, chunks * bd, bd], h), "o": fp32([bh, length, bd], o)}, carrier)


def attention_score(carrier):
    """Column sums of exp2(q k^T * scale - m) inside a sliding window."""
    assert carrier == "binary64"
    z, heads, kv_heads, n_ctx, round_ctx, nkv, bm, bn, d = 1, 2, 1, 3, 4, 3, 2, 2, 2
    offset, size, sm_scale = 1, 2, 0.5
    q = values(z * heads * n_ctx * d, 4)
    k = values(z * kv_heads * nkv * d, 4, 5, 13)
    m = values(z * heads * round_ctx, 8, 7, 17)
    qk_scale = sm_scale * 1.4426950408889634
    out = [None] * (z * heads * nkv)
    for hz in range(z * heads):
        zi, h = divmod(hz, heads)
        hkv = h // (heads // kv_heads)
        for start_n in range(2):
            cols = [start_n * bn + n for n in range(bn)]
            kt = transpose([[k[((zi * kv_heads + hkv) * nkv + c) * d + e] if c < nkv else 0.0
                             for e in range(d)] for c in cols])
            acc = [0.0] * bn
            for start_m in range(0, n_ctx, bm):
                rows = [start_m + r for r in range(bm)]
                qt = [[q[((zi * heads + h) * n_ctx + i) * d + e] if i < n_ctx else 0.0 for e in range(d)]
                      for i in rows]
                mt = [m[hz * round_ctx + i] if i < n_ctx else 0.0 for i in rows]
                p = []
                for r, (row, i) in enumerate(zip(dot(qt, kt), rows)):
                    line = []
                    for c, x in enumerate(row):
                        dist = r - c + start_m - start_n * bn + offset
                        value = math.exp2((0.0 + x) * qk_scale - mt[r])
                        line.append(value if 0 <= dist < size and i < n_ctx else 0.0)
                    p.append(line)
                acc = [a + lane_sum(exact, column) for a, column in zip(acc, transpose(p))]
            for c, a in zip(cols, acc):
                if c < nkv:
                    out[(zi * heads + h) * nkv + c] = a
    return case("attention_score", "_score_kernel",
                "AttentionScoreTileChecked.Reused.TypedSource.originalKernel", [2, z * heads],
                {"SLIDING_WINDOW": 1, "COMPLEMENT_SLIDING_WINDOW": 0, "IS_EVEN_M": 0, "IS_EVEN_N": 0,
                 "BLOCK_M": bm, "BLOCK_DMODEL": d, "BLOCK_N": bn},
                ["Q", "K", "M", ("sm_scale", sm_scale), "Out",
                 ("stride_qz", heads * n_ctx * d), ("stride_qh", n_ctx * d), ("stride_qm", d), ("stride_qk", 1),
                 ("stride_kz", kv_heads * nkv * d), ("stride_kh", nkv * d), ("stride_kn", d), ("stride_kk", 1),
                 ("stride_oz", heads * nkv), ("stride_oh", nkv), ("stride_on", 1),
                 ("Z", z), ("H", heads), ("H_KV", kv_heads), ("N_CTX", n_ctx), ("ROUND_CTX", round_ctx),
                 ("NKV_CTX", nkv), ("sliding_window_offset", offset), ("sliding_window_size", size)],
                {"Q": fp32([z, heads, n_ctx, d], q), "K": fp32([z, kv_heads, nkv, d], k),
                 "M": fp32([z * heads, round_ctx], m)},
                {"Out": fp32([z, heads, nkv], out)}, carrier)


def add(a, b):
    return [[x + y for x, y in zip(r1, r2)] for r1, r2 in zip(a, b)]


def scaled(a, s):
    return [[x * s for x in row] for row in a]


def rows_of(x, base, width, length):
    """Rows `base + i` (zero beyond `length`) of a row-major [.., width] tensor."""
    return lambda indices: [[x[(base + i) * width + d] if i < length else 0.0 for d in range(width)]
                            for i in indices]


def flash_attn(carrier):
    """Causal base-2 online softmax over block pointers; `L` stores max + log2(denom)."""
    assert carrier == "binary64"
    heads, seq, dim, bm, bn, sm_scale = 2, 3, 2, 2, 2, 0.5
    q = values(heads * seq * dim, 4)
    k = values(heads * seq * dim, 4, 5, 13)
    v = values(heads * seq * dim, 8, 7, 17)
    qk_scale = sm_scale * 1.44269504
    lse, out = [None] * (heads * seq), [None] * (heads * seq * dim)
    for h in range(heads):
        qrows, krows, vrows = (rows_of(x, h * seq, dim, seq) for x in (q, k, v))
        for start_m in range(2):
            rows = [start_m * bm + r for r in range(bm)]
            qt = scaled(qrows(rows), qk_scale)
            m, denom, acc = fresh(bm, dim)
            for start_n in range(0, min((start_m + 1) * bm, seq), bn):
                keys = [start_n + n for n in range(bn)]
                raw = dot(qt, transpose(krows(keys)))
                p_rows = []
                for r, i in enumerate(rows):
                    qk = [(0.0 if i >= j and j < seq else NEG_INF) + x for x, j in zip(raw[r], keys)]
                    m_new = max(m[r], max(qk))
                    alpha = math.exp2(m[r] - m_new)
                    p = [math.exp2(x - m_new) for x in qk]
                    acc[r] = [a * (denom[r] * 0 + alpha) for a in acc[r]]
                    denom[r] = denom[r] * alpha + total(p)
                    m[r] = m_new
                    p_rows.append(p)
                acc = add(acc, dot(p_rows, vrows(keys)))
            for r, i in enumerate(rows):
                if i < seq:
                    lse[h * seq + i] = m[r] + math.log2(denom[r])
                    out[(h * seq + i) * dim:(h * seq + i + 1) * dim] = [a / denom[r] for a in acc[r]]
    strides = [(f"stride_{x}_{a}", n) for x in "qkvo" for a, n in
               (("bs", heads * seq * dim), ("head", seq * dim), ("seqlen", dim), ("dim", 1))]
    shape = [1, heads, seq, dim]
    return case("flash_attn", "_fwd_kernel", "FlashAttn.ActualSource.bodyKernel", [2, heads, 1],
                {"BLOCK_M": bm, "DIM": dim, "BLOCK_N": bn, "IS_CAUSAL": 1},
                ["Q", "K", "V", ("sm_scale", sm_scale), "L", "O", *strides,
                 ("BS", 1), ("HEAD", heads), ("SEQLEN", seq)],
                {"Q": fp32(shape, q), "K": fp32(shape, k), "V": fp32(shape, v)},
                {"L": fp32([heads, seq], lse), "O": fp32(shape, out)}, carrier)


def preprocess_attention(shifted):
    """Two complete 128-row blocks exercise both the multiply and shift on pid 1."""
    rows, width = 256, 2
    shape = [rows, width]
    out = values(rows * width, 4)
    grad = values(rows * width, 8, step=5, modulus=13)
    denom = [2 ** (row % 3) for row in range(rows)]
    scaled = [value / denom[i // width] for i, value in enumerate(grad)]
    delta = [sum(out[i] * scaled[i] for i in range(start, start + width))
             for start in range(0, len(out), width)]
    function = "_bwd_preprocess_shifted" if shifted else "_bwd_preprocess"
    kernel = "preprocessShiftedTypedKernel" if shifted else "preprocessTypedKernel"
    return case("triton_attention" + function, function, "TritonAttentionScalarABI.Source." + kernel,
                [2], {"BLOCK_M": 128, "D_HEAD": width}, ["Out", "DO", "L", "NewDO", "Delta"],
                {"Out": fp32(shape, out), "DO": fp32(shape, grad), "L": fp32([rows], denom)},
                {"NewDO": fp32(shape, scaled), "Delta": fp32([rows], delta)},
                "binary64", source_task="triton_attention")


def triton_attention(carrier):
    """Causal online softmax with `p` and `acc` renormalised by `1 / l` every block."""
    assert carrier == "binary64"
    heads, n, dim, bm, bn, sm_scale = 2, 4, 2, 2, 2, 0.5
    q = values(heads * n * dim, 4)
    k = values(heads * n * dim, 4, 5, 13)
    v = values(heads * n * dim, 8, 7, 17)
    l_out, m_out, out = [None] * (heads * n), [None] * (heads * n), [None] * (heads * n * dim)
    for h in range(heads):
        qrows, krows, vrows = (rows_of(x, h * n, dim, n) for x in (q, k, v))
        for start_m in range(n // bm):
            rows = [start_m * bm + r for r in range(bm)]
            qt = qrows(rows)
            m, l, acc = fresh(bm, dim)
            for start_n in range(0, (start_m + 1) * bm, bn):
                keys = [start_n + c for c in range(bn)]
                raw = dot(qt, transpose(krows(keys)))
                p_rows = []
                for r, i in enumerate(rows):
                    qk = [(0.0 + x) * sm_scale for x in raw[r]]
                    qk = [x if i >= j else NEG_INF for x, j in zip(qk, keys)]
                    m_curr = max(max(qk), m[r])
                    l_prev = l[r] * math.exp(m[r] - m_curr)
                    p = [math.exp(x - m_curr) for x in qk]
                    l_curr = total(p) + l_prev
                    l_rcp = 1.0 / l_curr
                    p_rows.append([x * l_rcp for x in p])
                    acc[r] = [a * (l_prev * l_rcp) for a in acc[r]]
                    l[r], m[r] = l_curr, m_curr
                acc = add(acc, dot(p_rows, vrows(keys)))
            for r, i in enumerate(rows):
                l_out[h * n + i], m_out[h * n + i] = l[r], m[r]
                out[(h * n + i) * dim:(h * n + i + 1) * dim] = acc[r]
    strides = [(f"stride_{x}{a}", s) for x, names in
               (("q", "zhmk"), ("k", "zhnk"), ("v", "zhkn"), ("o", "zhmn"))
               for a, s in zip(names, (heads * n * dim, n * dim, dim, 1))]
    shape = [1, heads, n, dim]
    return case("triton_attention", "_fwd_kernel",
                "TritonAttentionScalarABI.Source.forwardTypedKernel", [n // bm, heads, 1],
                {"BLOCK_M": bm, "BLOCK_DMODEL": dim, "BLOCK_N": bn},
                ["Q", "K", "V", ("sm_scale", sm_scale), "L", "M", "Out", *strides,
                 ("Z", 1), ("H", heads), ("N_CTX", n), ("D0", heads * n)],
                {"Q": fp32(shape, q), "K": fp32(shape, k), "V": fp32(shape, v)},
                {"L": fp32([heads, n], l_out), "M": fp32([heads, n], m_out),
                 "Out": fp32(shape, out)}, carrier)


def attention_fwd_triton3(carrier):
    """First-and-last stage (`INIT`, `END`) of the staged attention: `M` holds max + log2(l)."""
    assert carrier == "binary64"
    heads, n_ctx, round_ctx, dim, bm, bn, sm_scale = 2, 3, 4, 2, 2, 2, 0.5
    q = values(heads * n_ctx * dim, 4)
    k = values(n_ctx * dim, 4, 5, 13)
    v = values(n_ctx * dim, 8, 7, 17)
    qk_scale = sm_scale * 1.4426950408889634
    krows, vrows = rows_of(k, 0, dim, n_ctx), rows_of(v, 0, dim, n_ctx)
    m_out, out = [None] * (heads * round_ctx), [None] * (heads * round_ctx * dim)
    for h in range(heads):
        qrows = rows_of(q, h * n_ctx, dim, n_ctx)
        for start_m in range(2):
            rows = [start_m * bm + r for r in range(bm)]
            qt = qrows(rows)
            m, l, acc = [NEG_INF] * bm, [1.0] * bm, [[0.0] * dim for _ in rows]
            for start_n in range(0, n_ctx, bn):
                keys = [start_n + c for c in range(bn)]
                raw = dot(qt, transpose(krows(keys)))
                p_rows = []
                for r in range(bm):
                    qk = [(0.0 + x) * qk_scale for x in raw[r]]
                    qk = [x if j < n_ctx else NEG_INF for x, j in zip(qk, keys)]
                    m_ij = max(m[r], max(qk))
                    p = [math.exp2(x - m_ij) for x in qk]
                    alpha = math.exp2(m[r] - m_ij)
                    l[r] = l[r] * alpha + total(p)
                    acc[r] = [a * alpha for a in acc[r]]
                    m[r] = m_ij
                    p_rows.append(p)
                acc = add(acc, dot(p_rows, vrows(keys)))
            for r, i in enumerate(rows):
                m_out[h * round_ctx + i] = m[r] + math.log2(l[r])
                out[(h * round_ctx + i) * dim:(h * round_ctx + i + 1) * dim] = [a / l[r] for a in acc[r]]
    strides = []
    for x, names, sizes in (("q", "zhmk", (heads * n_ctx * dim, n_ctx * dim, dim, 1)),
                            ("k", "zhnk", (n_ctx * dim, n_ctx * dim, dim, 1)),
                            ("v", "zhkn", (n_ctx * dim, n_ctx * dim, dim, 1)),
                            ("o", "zhmn", (heads * round_ctx * dim, round_ctx * dim, dim, 1))):
        strides += [(f"stride_{x}{a}", s) for a, s in zip(names, sizes)]
    return case("attention_fwd_triton3", "_attn_fwd", "AttentionFwdTriton3ScalarCast.sourceKernel",
                [2, heads],
                {"IS_EVEN_M": 0, "IS_EVEN_N": 0, "BLOCK_M": bm, "BLOCK_DMODEL": dim,
                 "BLOCK_N": bn, "END": 1, "INIT": 1, "SLIDING_WINDOW": 0,
                 "COMPLEMENT_SLIDING_WINDOW": 0},
                ["Q", "K", "V", ("sm_scale", sm_scale), "M", "Out", "L", *strides, ("Z", 1),
                 ("H", heads), ("H_KV", 1), ("N_CTX", n_ctx), ("ROUND_CTX", round_ctx),
                 ("NKV_CTX", n_ctx), ("sliding_window_offset", 0), ("sliding_window_size", 0)],
                {"Q": fp32([1, heads, n_ctx, dim], q), "K": fp32([1, 1, n_ctx, dim], k),
                 "V": fp32([1, 1, n_ctx, dim], v), "L": fp32([heads, round_ctx], [0.0] * (heads * round_ctx))},
                {"M": fp32([heads, round_ctx], m_out), "Out": fp32([1, heads, round_ctx, dim], out)},
                carrier)


def block_sparse_attn(carrier):
    """CSR block-sparse causal attention; each third-axis program owns one output channel block."""
    assert carrier == "binary64"
    heads, seq, bm, bn, bd, nd, scale = 2, 5, 2, 2, 2, 2, 0.5
    dim = bd * nd
    row_index = [[0, 1, 3, 6], [0, 1, 2, 4]]  # head 0: dense causal; head 1: sparse
    col_index = [[0, 0, 1, 0, 1, 2], [0, 1, 0, 2, 0, 0]]
    q = values(heads * seq * dim, 4)
    k = values(seq * dim, 4, 5, 13)
    v = values(seq * dim, 8, 7, 17)
    krows, vrows = rows_of(k, 0, dim, seq), rows_of(v, 0, dim, seq)
    out = [None] * (heads * seq * dim)
    for h in range(heads):
        qrows = rows_of(q, h * seq, dim, seq)
        for start_m in range(3):
            rows = [start_m * bm + r for r in range(bm)]
            for channel in range(nd):
                state = fresh(bm, bd)
                for index in range(row_index[h][start_m], row_index[h][start_m + 1]):
                    keys = [col_index[h][index] * bn + c for c in range(bn)]
                    qk = [[0.0] * bn for _ in rows]
                    for block in range(nd):
                        cols = slice(block * bd, block * bd + bd)
                        qt = [row[cols] for row in qrows(rows)]
                        kt = transpose([row[cols] for row in krows(keys)])
                        qk = add(qk, dot(qt, kt))
                    qk = [[x * scale + (0.0 if i >= j else NEG_INF) for x, j in zip(row, keys)]
                          for row, i in zip(qk, rows)]
                    vt = [row[channel * bd:channel * bd + bd] for row in vrows(keys)]
                    rescaled_block(state, qk, vt)
                for r, i in enumerate(rows):
                    if i < seq:
                        base = (h * seq + i) * dim + channel * bd
                        out[base:base + bd] = state[2][r]
    q_strides = [("stride_qb", heads * seq * dim), ("stride_qh", seq * dim), ("stride_qm", dim), ("stride_qd", 1)]
    kv_strides = [(f"stride_{x}{a}", s) for x in "kv" for a, s in
                  (("b", seq * dim), ("h", seq * dim), ("n", dim), ("d", 1))]
    return case("block_sparse_attn", "block_sparse_attention_kernel",
                "BlockSparseAttn.KernelOnly.originalKernel", [3, heads, nd],
                {"BLOCK_M": bm, "EVEN_M": 0, "BLOCK_N": bn, "EVEN_N": 0, "BLOCK_D": bd,
                 "NUM_D_BLOCKS": nd},
                ["out", "Q", "K", "V", "layout_csr_row_indices", "layout_csr_col_indices",
                 ("layout_csr_row_stride_h", 4), ("layout_csr_col_stride_h", 6), ("num_layout", 2),
                 ("softmax_scale", scale), *q_strides, *kv_strides,
                 ("stride_ob", heads * seq * dim), ("stride_oh", seq * dim), ("stride_om", dim),
                 ("num_heads", heads), ("num_kv_heads", 1), ("total_seq_len", seq)],
                {"Q": fp32([1, heads, seq, dim], q), "K": fp32([1, 1, seq, dim], k),
                 "V": fp32([1, 1, seq, dim], v),
                 "layout_csr_row_indices": int32([2, 4], sum(row_index, [])),
                 "layout_csr_col_indices": int32([2, 6], sum(col_index, []))},
                {"out": fp32([1, heads, seq, dim], out)}, carrier)


def lightning_attention(carrier):
    """Causal linear attention per block: masked (q k^T) v plus q times the running k^T v."""
    assert carrier == "binary64"
    heads, n, d, e, block, model = 2, 3, 2, 4, 2, 2
    q = values(heads * n * d, 4)
    k = values(heads * n * d, 4, 5, 13)
    v = values(heads * n * e, 8, 7, 17)
    out = [None] * (heads * n * e)
    for h in range(heads):
        qrows, krows = rows_of(q, h * n, d, n), rows_of(k, h * n, d, n)
        vrows = rows_of(v, h * n, e, n)
        for channel in range(e // model):
            kv = [[0.0] * model for _ in range(d)]
            for i in range(2):
                rows = [i * block + r for r in range(block)]
                qt, kt = qrows(rows), transpose(krows(rows))
                vt = [row[channel * model:channel * model + model] for row in vrows(rows)]
                qk = [[x if r >= c else 0.0 for c, x in enumerate(row)] for r, row in enumerate(dot(qt, kt))]
                o = add(dot(qk, vt), dot(qt, kv))
                for r, t in enumerate(rows):
                    if t < n:
                        base = (h * n + t) * e + channel * model
                        out[base:base + model] = o[r]
                kv = add(kv, dot(kt, vt))
    return case("lightning_attention", "_fwd_kernel", "LightningAttention.KernelOnly.forwardKernel",
                [heads, e // model],
                {"b": 1, "h": heads, "n": n, "d": d, "e": e, "BLOCK": block, "NUM_BLOCK": 2,
                 "BLOCK_MODEL": model},
                ["Q=query", "K=key", "V=value", "Out=output"],
                {"query": fp32([1, heads, n, d], q), "key": fp32([1, heads, n, d], k),
                 "value": fp32([1, heads, n, e], v)},
                {"output": fp32([1, heads, n, e], out)}, carrier)


def lightning_backward(inter, candidate):
    """The inter pass takes the intra gradients as in/out buffers, including untouched rows."""
    shape = [1, 2, 3, 2]
    q, k = values(12, 4), values(12, 4, 5, 13)
    v, grad = values(12, 8, 7, 17), values(12, 8, 3, 11)
    inputs = {p: fp32(shape, data) for p, data in
              zip(("query", "key", "value", "incoming"), (q, k, v, grad))}

    def gradients(full):
        dq, dk, dv = ([0.0] * 12 for _ in range(3))
        for h in range(2):
            for i in range(3):
                a = (3 * h + i) * 2
                for j in range(0 if full else i // 2 * 2, i + 1):
                    b = (3 * h + j) * 2
                    s = sum(q[a + d] * k[b + d] for d in range(2))
                    ds = sum(grad[a + d] * v[b + d] for d in range(2))
                    for d in range(2):
                        dq[a + d] += ds * k[b + d]
                        dk[b + d] += ds * q[a + d]
                        dv[b + d] += s * grad[a + d]
        return {p: fp32(shape, data) for p, data in
                zip(("queryGradient", "keyGradient", "valueGradient"), (dq, dk, dv))}

    if inter:
        inputs.update(gradients(False))
    stage = "inter" if inter else "intra"
    fn = "_bwd_" + stage + "_kernel" + ("_candidate" if candidate else "")
    decl = "LightningAttention.KernelOnly." + stage + ("Candidate" if candidate else "") + "Kernel"
    return case("lightning_attention" + fn, fn, decl, [2] if inter else [2, 2],
                {"b": 1, "h": 2, "n": 3, "d": 2, "e": 2, "BLOCK": 2, "NUM_BLOCK": 2,
                 "CBLOCK": 1, "NUM_CBLOCK": 2},
                ["Q=query", "K=key", "V=value", "DO=incoming", "DQ=queryGradient",
                 "DK=keyGradient", "DV=valueGradient"], inputs, gradients(inter), "binary64",
                source_task="lightning_attention")


def triton_backward():
    """Pre-scaled incoming gradients. DQ accumulates across two key blocks per head."""
    shape = [1, 2, 4, 2]
    q, k = values(16, 8), values(16, 8, 5, 13)
    v, grad = values(16, 8, 7, 17), values(16, 8, 3, 11)
    m, delta = values(8, 8), values(8, 8, 3, 11)
    dq, dk, dv = ([0.0] * 16 for _ in range(3))
    for r in range(8):
        i = 2 * r
        for j in range(8 * (r // 4), i + 1, 2):
            p = math.exp(0.5 * sum(q[i + d] * k[j + d] for d in range(2)) - m[r])
            ds = 0.5 * p * (sum(grad[i + d] * v[j + d] for d in range(2)) - delta[r])
            for d in range(2):
                dq[i + d] += ds * k[j + d]
                dk[j + d] += ds * q[i + d]
                dv[j + d] += p * grad[i + d]
    strides = [(f"stride_{x}{a}", s) for x, names in (("q", "zhmk"), ("k", "zhnk"), ("v", "zhkn"))
               for a, s in zip(names, (16, 8, 2, 1))]
    return case("triton_attention_bwd", "_bwd_kernel", "TritonAttentionScalarABI.Source.backwardTypedKernel",
                [2], {"BLOCK_M": 2, "BLOCK_DMODEL": 2, "BLOCK_N": 2},
                ["Q", "K", "V", ("sm_scale", 0.5), "Out", "DO", "DQ", "DK", "DV", "L", "M", "D",
                 *strides, ("Z", 1), ("H", 2), ("N_CTX", 4), ("D0", 8), ("num_block", 2)],
                {"Q": fp32(shape, q), "K": fp32(shape, k), "V": fp32(shape, v),
                 "Out": fp32(shape, values(16, 4)), "DO": fp32(shape, grad), "DQ": fp32(shape, [0.0] * 16),
                 "L": fp32([2, 4], [1.0] * 8), "M": fp32([2, 4], m), "D": fp32([2, 4], delta)},
                {"DQ": fp32(shape, dq), "DK": fp32(shape, dk), "DV": fp32(shape, dv)},
                "binary64", source_task="triton_attention")


def parallel_backward(retention, fused):
    """Differentiate the causal score pair by pair, independently of the tiled schedules."""
    shape, count, scale = [1, 2, 6, 2], 24, 0.5
    q, k = values(count, 4), values(count, 4, 5, 13)
    v, grad = values(count, 8, 7, 17), values(count, 8, 3, 11)
    dz = values(count // 2, 8, 5, 13)
    dq, dk, dv = ([0.0] * count for _ in range(3))
    for h in range(2):
        for i in range(6):
            a = (6 * h + i) * 2
            for j in range(i + 1):
                b = (6 * h + j) * 2
                raw = scale * sum(q[a + d] * k[b + d] for d in range(2))
                g = sum(grad[a + d] * v[b + d] for d in range(2))
                if retention:
                    decay = (1 - 2 ** (-5 - h)) ** (i - j)
                    score, ds = raw * decay, scale * decay * g
                else:
                    score, ds = raw * raw, 2 * raw * scale * (g + dz[a // 2])
                for d in range(2):
                    dq[a + d] += ds * k[b + d]
                    dk[b + d] += ds * q[a + d]
                    dv[b + d] += score * grad[a + d]
    inputs = {p: fp32(shape, data) for p, data in zip(("q", "k", "v", "do"), (q, k, v, grad))}
    outputs = {p: fp32([1, *shape], data) for p, data in zip(("dq", "dk", "dv"), (dq, dk, dv))}
    strides = [("s_qk_h", 12), ("s_qk_t", 2), ("s_qk_d", 1),
               ("s_vo_h", 12), ("s_vo_t", 2), ("s_vo_d", 1)]
    dims = {"B": 1, "H": 2, "T": 6}
    tiles = {"BTL": 4, "BTS": 2, "BK": 2, "BV": 2}
    if retention:
        base, fn = "parallel_retention_attention", "parallel_retention"
        decl = "ParallelRetentionAttention.Kernel." + (
            "fusedBackwardPastedKernel" if fused else "backwardPastedKernel")
        strides.extend(dims.items())
        constants = {**tiles, "DK": 2, "DV": 2}
    else:
        base, fn = "parallel_attention", "parallel_rebased"
        decl = "ParallelAttentionKernel." + ("fusedBackwardKernel" if fused else "backwardPastedKernel")
        inputs["dz"] = fp32(shape[:-1], dz)
        constants = {**dims, "K": 2, "V": 2, **tiles}
    suffix = "_bwd_fused" if fused else "_bwd"
    return case(base + suffix, fn + suffix + "_kernel", decl, [1, 2, 2], constants,
                [*inputs, *outputs, *strides, ("scale", scale)], inputs, outputs, "binary64", source_task=base)


def parallel_forward(task, carrier):
    """Chunked parallel attention: rebased (squared scores, with normaliser `z`) or retention (decayed)."""
    assert carrier == "binary64"
    heads, t_len, dk, dv, btl, bts, scale = 2, 6, 2, 2, 4, 2, 0.5
    retention = task == "parallel_retention_attention"
    q = values(heads * t_len * dk, 4)
    k = values(heads * t_len * dk, 4, 5, 13)
    v = values(heads * t_len * dv, 8, 7, 17)
    o, z = [None] * (heads * t_len * dv), [None] * (heads * t_len)
    for h in range(heads):
        qrows, krows = rows_of(q, h * t_len, dk, t_len), rows_of(k, h * t_len, dk, t_len)
        vrows = rows_of(v, h * t_len, dv, t_len)
        decay = math.log2(1 - math.exp2(-5 - h * 1.0))
        for chunk in range(2):
            rows = [chunk * btl + r for r in range(btl)]
            bq = scaled(qrows(rows), scale)
            bo, bz = [[0.0] * dv for _ in rows], [0.0] * btl
            for start in range(0, chunk * btl, bts):
                keys = [start + c for c in range(bts)]
                s = dot(bq, transpose(krows(keys)))
                if retention:
                    s = [[x * math.exp2((bts - c) * decay) for c, x in enumerate(row)] for row in s]
                    bo = scaled(bo, math.exp2(decay * bts))
                else:
                    s = [[x * x for x in row] for row in s]
                    bz = [a + total(row) for a, row in zip(bz, s)]
                bo = add(bo, dot(s, vrows(keys)))
            if retention:
                bo = [[x * math.exp2(r * decay) for x in row] for r, row in enumerate(bo)]
            for offset, start in enumerate(range(chunk * btl, (chunk + 1) * btl, bts)):
                keys = [start + c for c in range(bts)]
                local = [offset * bts + c for c in range(bts)]
                s = dot(bq, transpose(krows(keys)))
                if retention:
                    s = [[x * (math.exp2((r - c) * decay) if r >= c else 0.0) for x, c in zip(row, local)]
                         for r, row in enumerate(s)]
                else:
                    s = [[x * x if r >= c else 0.0 for x, c in zip(row, local)] for r, row in enumerate(s)]
                    bz = [a + total(row) for a, row in zip(bz, s)]
                bo = add(bo, dot(s, vrows(keys)))
            for r, i in enumerate(rows):
                if i < t_len:
                    o[(h * t_len + i) * dv:(h * t_len + i + 1) * dv] = bo[r]
                    z[h * t_len + i] = bz[r]
    strides = [("s_qk_h", t_len * dk), ("s_qk_t", dk), ("s_qk_d", 1),
               ("s_vo_h", t_len * dv), ("s_vo_t", dv), ("s_vo_d", 1)]
    inputs = {"q": fp32([1, heads, t_len, dk], q), "k": fp32([1, heads, t_len, dk], k),
              "v": fp32([1, heads, t_len, dv], v)}
    grid = [1, 2, heads]
    if retention:
        return case(task, "parallel_retention_fwd_kernel",
                    "ParallelRetentionAttention.Kernel.forwardPastedKernel", grid,
                    {"BTL": btl, "BTS": bts, "BK": dk, "BV": dv, "DK": dk, "DV": dv},
                    ["q", "k", "v", "o", *strides, ("B", 1), ("H", heads), ("T", t_len), ("scale", scale)],
                    inputs, {"o": fp32([1, 1, heads, t_len, dv], o)}, carrier)
    return case(task, "parallel_rebased_fwd_kernel", "ParallelAttentionKernel.forwardPastedKernel", grid,
                {"K": dk, "V": dv, "BTL": btl, "BTS": bts, "BK": dk, "BV": dv},
                ["q", "k", "v", "o", "z", *strides, ("scale", scale), ("B", 1), ("H", heads), ("T", t_len)],
                inputs, {"o": fp32([1, 1, heads, t_len, dv], o), "z": fp32([1, 1, heads, t_len], z)},
                carrier)


def cdiv(a, b):
    return -(-a // b)


def scaled_exp2_block(state, qk_rows, v):
    """One base-2 online-softmax block with `l_i` and `acc` rescaled before `acc += tl.dot(p, v)`.

    `qk_rows[r]` is the already masked and scaled score row."""
    m, l, acc = state
    p_rows = []
    for r, qk in enumerate(qk_rows):
        m_ij = max(m[r], max(qk))
        p = [math.exp2(x - m_ij) for x in qk]
        alpha = math.exp2(m[r] - m_ij)
        l[r] = l[r] * alpha + total(p)
        acc[r] = [a * alpha for a in acc[r]]
        m[r] = m_ij
        p_rows.append(p)
    acc[:] = add(acc, dot(p_rows, v))


def attention_fwd_triton2(carrier):
    """`_attn_fwd`: every key block, `qk = dot(q, k) * q_scale * k_scale`, `l_i` starting at 1.

    The inner loop computes `acc += tl.dot(p, v, out_dtype=tl.float16)`; the FP16 casts of
    `p`, `v` and the dot result are exact on the binary64 carrier. The head tile is the
    source's 128 lanes masked to 96 channels."""
    assert carrier == "binary64"
    heads, n_ctx, dim, bm, bn = 2, 3, 96, 2, 2
    qb, kb = cdiv(n_ctx, bm), cdiv(n_ctx, bn)
    q = values(heads * n_ctx * dim, 16)
    k = values(heads * n_ctx * dim, 16, 5, 13)
    v = values(heads * n_ctx * dim, 8, 7, 17)
    q_scale = [0.5, 0.75, 1.25, 1.0]
    k_scale = [1.5, 0.25, 0.5, 2.0]
    out = [None] * (heads * n_ctx * dim)
    for h in range(heads):
        qrows, krows, vrows = (rows_of(x, h * n_ctx, dim, n_ctx) for x in (q, k, v))
        for start_m in range(qb):
            rows = [start_m * bm + r for r in range(bm)]
            qt, qs = qrows(rows), q_scale[h * qb + start_m]
            state = [NEG_INF] * bm, [1.0] * bm, [[0.0] * dim for _ in rows]
            for block, start_n in enumerate(range(0, n_ctx, bn)):
                keys = [start_n + c for c in range(bn)]
                ks = k_scale[h * kb + block]
                raw = dot(qt, transpose(krows(keys)))
                qk = [[x * qs * ks if j < n_ctx else NEG_INF for x, j in zip(row, keys)] for row in raw]
                scaled_exp2_block(state, qk, vrows(keys))
            for r, i in enumerate(rows):
                if i < n_ctx:
                    out[(h * n_ctx + i) * dim:(h * n_ctx + i + 1) * dim] = [
                        a / state[1][r] for a in state[2][r]]
    strides = [(f"stride_{x}{a}", s) for x, names in (("q", "zhmk"), ("k", "zhnk"), ("v", "zhkn"),
                                                      ("o", "zhmn"))
               for a, s in zip(names, (heads * n_ctx * dim, n_ctx * dim, dim, 1))]
    shape = [1, heads, n_ctx, dim]
    return case("attention_fwd_triton2", "_attn_fwd", "AttentionFwdTriton2.originalKernel", [qb, heads],
                {"HEAD_DIM": dim, "BLOCK_M": bm, "BLOCK_N": bn, "STAGE": 1},
                ["Q", "K", "V", "Q_scale", "K_scale", "Out", *strides, ("Z", 1), ("H", heads),
                 ("N_CTX", n_ctx)],
                {"Q": fp32(shape, q), "K": fp32(shape, k), "V": fp32(shape, v),
                 "Q_scale": fp32([1, heads, qb], q_scale), "K_scale": fp32([1, heads, kb], k_scale)},
                {"Out": bf16(shape, out)}, carrier)


def attn_fwd_triton(carrier):
    """`_attn_fwd_repaired` with `STAGE = 3`: keys before the row block, then the causal diagonal block.

    Both passes compute `acc += tl.dot(p, v.to(tl.float16), out_dtype=tl.float16)`, exact on the
    binary64 carrier; `l_i` starts at 1 and the diagonal pass offsets `K_scale` by `lo // BLOCK_N`."""
    assert carrier == "binary64"
    heads, n_ctx, dim, block_d, bm, bn = 2, 5, 3, 4, 4, 2
    qb, kb = cdiv(n_ctx, bm), cdiv(n_ctx, bn)
    q = values(heads * n_ctx * dim, 4)
    k = values(heads * n_ctx * dim, 4, 5, 13)
    v = values(heads * n_ctx * dim, 8, 7, 17)
    q_scale = [0.5, 1.25, 0.75, 1.0]
    k_scale = [1.5, 0.5, 2.0, 0.25, 1.0, 0.75]
    out = [None] * (heads * n_ctx * dim)
    for h in range(heads):
        qrows, krows, vrows = (rows_of(x, h * n_ctx, dim, n_ctx) for x in (q, k, v))
        for start_m in range(qb):
            rows = [start_m * bm + r for r in range(bm)]
            qt, qs = qrows(rows), q_scale[h * qb + start_m]
            state = [NEG_INF] * bm, [1.0] * bm, [[0.0] * dim for _ in rows]
            for lo, hi, causal in ((0, start_m * bm, False),
                                   (start_m * bm, min((start_m + 1) * bm, n_ctx), True)):
                for block, start_n in enumerate(range(lo, hi, bn)):
                    keys = [start_n + c for c in range(bn)]
                    ks = k_scale[h * kb + lo // bn + block]
                    raw = dot(qt, transpose(krows(keys)))
                    qk = [[x * qs * ks if j < n_ctx and (i >= j or not causal) else NEG_INF
                           for x, j in zip(row, keys)] for row, i in zip(raw, rows)]
                    scaled_exp2_block(state, qk, vrows(keys))
            for r, i in enumerate(rows):
                if i < n_ctx:
                    out[(h * n_ctx + i) * dim:(h * n_ctx + i + 1) * dim] = [
                        a / state[1][r] for a in state[2][r]]
    strides = [(f"stride_{x}{a}", s) for x, names in (("q", "zhmk"), ("k", "zhnk"), ("v", "zhkn"),
                                                      ("o", "zhmn"))
               for a, s in zip(names, (heads * n_ctx * dim, n_ctx * dim, dim, 1))]
    shape = [1, heads, n_ctx, dim]
    return case("attn_fwd_triton", "_attn_fwd_repaired", "AttnFwdTriton.originalKernel", [qb, heads],
                {"HEAD_DIM": dim, "BLOCK_DMODEL": block_d, "BLOCK_M": bm, "BLOCK_N": bn, "STAGE": 3},
                ["Q", "K", "V", "Q_scale", "K_scale", "Out", *strides, ("Z", 1), ("H", heads),
                 ("N_CTX", n_ctx)],
                {"Q": fp32(shape, q), "K": fp32(shape, k), "V": fp32(shape, v),
                 "Q_scale": fp32([1, heads, qb], q_scale), "K_scale": fp32([1, heads, kb], k_scale)},
                {"Out": bf16(shape, out)}, carrier)


def mixed_sparse_attention(carrier):
    """Vertical-slash sparse attention: count-selected key blocks (causal), then explicit key
    columns (not causal), each with the `m_safe` base-2 online softmax.

    A row block with neither blocks nor columns keeps `l_i = 0` and stores zeros. The FP16 casts
    of `q`, `k`, `v`, `p` and the result are exact on the binary64 carrier.
    The int32 metadata is read through natural-number loads (`with_triton_natural_reads`)."""
    assert carrier == "binary64"
    heads, n_ctx, dim, bm, bn, sm_scale = 2, 5, 4, 2, 2, 0.5
    num_rows, nnz_s, nnz_v, seqlen = cdiv(n_ctx, bm), 2, 3, 5
    # Unused capacity holds in-sequence positions (block 0, column 2): reading it would change
    # the result. Head 0, row block 0 selects nothing and stores zeros.
    block_count = [[0, 1, 1], [0, 1, 2]]
    block_offset = [[[0, 0], [2, 0], [4, 0]], [[0, 0], [0, 0], [2, 4]]]
    column_count = [[0, 2, 1], [1, 0, 3]]
    column_index = [[[2, 2, 2], [0, 1, 2], [0, 2, 2]], [[0, 2, 2], [2, 2, 2], [0, 1, 3]]]
    q = values(heads * n_ctx * dim, 4)
    k = values(heads * n_ctx * dim, 4, 5, 13)
    v = values(heads * n_ctx * dim, 8, 7, 17)
    qk_scale = sm_scale * 1.44269504
    out = [None] * (heads * n_ctx * dim)
    for h in range(heads):
        qrows, krows, vrows = (rows_of(x, h * n_ctx, dim, seqlen) for x in (q, k, v))
        for start_m in range(num_rows):
            if start_m * bm >= seqlen:
                continue
            rows = [start_m * bm + r for r in range(bm)]
            qt = [[x * qk_scale for x in row] for row in qrows(rows)]
            m, l, acc = [NEG_INF] * bm, [0.0] * bm, [[0.0] * dim for _ in rows]

            def update(keys, loaded, valid):
                """`k`/`v` rows load where `loaded`; scores outside `valid` start at -inf."""
                nonlocal acc
                rows_at = [j if ok else seqlen for j, ok in zip(keys, loaded)]  # row `seqlen` reads as zero
                raw = dot(qt, transpose(krows(rows_at)))
                p_rows = []
                for r in range(bm):
                    qk = [(0.0 if ok else NEG_INF) + x for x, ok in zip(raw[r], valid[r])]
                    m_new = max(m[r], max(qk))
                    m_safe = 0.0 if m_new == NEG_INF else m_new
                    alpha = math.exp2(m[r] - m_safe)
                    p = [math.exp2(x - m_safe) for x in qk]
                    acc[r] = [a * (l[r] * 0 + alpha) for a in acc[r]]
                    l[r] = l[r] * alpha + total(p)
                    m[r] = m_new
                    p_rows.append(p)
                acc = add(acc, dot(p_rows, vrows(rows_at)))

            for index in range(block_count[h][start_m]):
                start_n = block_offset[h][start_m][index]
                keys = [start_n + c for c in range(bn)]
                loaded = [j < seqlen for j in keys]
                valid = [[i < seqlen and ok and j <= i for j, ok in zip(keys, loaded)] for i in rows]
                update(keys, loaded, valid)
            count = column_count[h][start_m]
            for start_n in range(0, count, bn):
                loaded = [start_n + c < count for c in range(bn)]
                keys = [column_index[h][start_m][start_n + c] if ok else 0 for c, ok in enumerate(loaded)]
                valid = [[i < seqlen and ok for ok in loaded] for i in rows]
                update(keys, loaded, valid)
            for r, i in enumerate(rows):
                if i < seqlen:
                    out[(h * n_ctx + i) * dim:(h * n_ctx + i + 1) * dim] = [
                        0.0 if l[r] == 0 else a / l[r] for a in acc[r]]
    strides = [(f"stride_{x}{a}", s) for x, names in (("q", "zhmk"), ("k", "zhnk"), ("v", "zhnk"),
                                                      ("o", "zhmk"))
               for a, s in zip(names, (heads * n_ctx * dim, n_ctx * dim, dim, 1))]
    shape = [1, heads, n_ctx, dim]
    flat = lambda nested: [x for row in nested for x in (flat(row) if isinstance(row, list) else [row])]
    return case("mixed_sparse_attention", "_triton_mixed_sparse_attn_fwd_kernel",
                "MixedSparseAttention.Whole002.TypedSource.FP16.sourceKernel", [num_rows, heads],
                {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_DMODEL": dim},
                ["Q", "K", "V", "seqlens", ("sm_scale", sm_scale), "block_count", "block_offset",
                 "column_count", "column_index", "Out", *strides, ("Z", 1), ("H", heads),
                 ("N_CTX", n_ctx), ("NUM_ROWS", num_rows), ("NNZ_S", nnz_s), ("NNZ_V", nnz_v)],
                {"Q": fp32(shape, q), "K": fp32(shape, k), "V": fp32(shape, v),
                 "seqlens": int32([1], [seqlen]),
                 "block_count": int32([1, heads, num_rows], flat(block_count)),
                 "block_offset": int32([1, heads, num_rows, nnz_s], flat(block_offset)),
                 "column_count": int32([1, heads, num_rows], flat(column_count)),
                 "column_index": int32([1, heads, num_rows, nnz_v], flat(column_index))},
                {"Out": fp32(shape, out)}, carrier)


def half_attention(task, carrier):
    # One tile with three live rows. Keep the 96/128 masks and head widths
    # of the scaled kernels. Use smaller kernel-level tiles than the wrappers.
    assert carrier == "binary64"
    biased = task in ("attention_kernel", "attention_kernel_aligned")
    llama = task == "attention_llama"
    causal = task == "attn_fwd_causal" or llama
    width = 16 if biased or llama else 128 if causal else 96
    shape = [1, 1, 3, width]
    dtype = "fp16" if biased or llama else "fp32"
    q, k, v = [[((i * mul + 2 * (i // width) + seed) % 11 - 5) / 8
                for i in range(3 * width)] for mul, seed in ((3, 2), (2, 4), (5, 1))]
    inputs = {name: (dtype, shape, data) for name, data in zip(("Q", "K", "V"), (q, k, v))}
    strides = [(f"stride_{key}", value) for key, value in zip(
        "qz qh qm qk kz kh kn kk vz vh vk vn oz oh om on".split(), [3*width, 3*width, width, 1]*4)]
    grid = [1, 1, 1]
    params = ["Q", "K", "V"]
    constants = {"BLOCK_M": 16, "BLOCK_N": 16}
    if biased:
        bias = [((i + i // 128) % 7 - 3) / 4 for i in range(3 * 128)]
        inputs["B0"] = ("fp16", [1, 1, 3, 128], bias)
        params += ["B0", ("sm_scale", 0.5), "Out", *strides,
                   ("stride_b0z", 384), ("stride_b0h", 384), ("stride_b0m", 128),
                   ("Z", 1), ("H", 1), ("N_CTX", 3), ("P_SEQ", 0)]
        constants.update(BIAS_LAST_SIZE=64, B0_NUMEL=128, BLOCK_DMODEL=width)
        if task == "attention_kernel":
            function, decl = "_fwd_kernel_aligned", "AttentionKernel.Whole001.TypedSource.originalKernel"
        else:
            function, decl = "_fwd_kernel_aligned_fp16", "AttentionKernelAligned.Pasted.originalHalfKernel"
    elif llama:
        grid = [1, 1]
        params += [("sm_scale", 0.5), "Out", *strides, ("N_HEAD", 1),
                   ("H", 3), ("N_CTX", 3), ("start_position", 0)]
        constants.update(IS_CAUSAL=1, BLOCK_DMODEL=width, USE_FP8=0)
        function, decl = "_fwd_kernel", "AttentionLlamaScalarABIChecked.halfKernel"
    else:
        inputs["Q_scale"] = fp32([1, 1, 1], [0.5])
        inputs["K_scale"] = fp32([1, 1, 1], [0.25])
        params += ["Q_scale", "K_scale", "Out", *strides, ("Z", 1), ("H", 1), ("N_CTX", 3)]
        constants.update(HEAD_DIM=width, STAGE=3 if causal else 1)
        function = "_attn_fwd"
        decl = ("AttnFwdCausal.TypedSource.repairedKernel" if causal else
                "AttentionForwardTriton.originalKernel")

    result = []
    for row in range(3):
        logits = []
        for col in range(row+1 if causal else 3):
            dot = sum(q[width*row+j] * k[width*col+j] for j in range(width))
            if biased:
                # The two pinned kernels differ on scaling the relative bias.
                relative = bias[128*row] + bias[128*row+64+col]
                logits.append(dot * 0.5 * 1.44269504 +
                              relative * (1.44269504 if task == "attention_kernel" else 1))
            else:
                logits.append(dot * 0.5 * (1 if llama else 0.25))
        exp = math.exp if llama else math.exp2
        weights = [exp(score - max(logits)) for score in logits]
        for j in range(width):
            result.append(sum(w * v[width*i+j] for i, w in enumerate(weights)) / sum(weights))

    return case(task, function, decl, grid, constants, params, inputs,
                {"Out": ("fp16", shape, result)}, carrier)


CASES = {
    "attention_kernel": lambda carrier: half_attention("attention_kernel", carrier),
    "attention_kernel_aligned": lambda carrier: half_attention("attention_kernel_aligned", carrier),
    "attention_llama": lambda carrier: half_attention("attention_llama", carrier),
    "attention_forward_triton": lambda carrier: half_attention("attention_forward_triton", carrier),
    "attn_fwd_causal": lambda carrier: half_attention("attn_fwd_causal", carrier),
    "flash_decode2_llama": lambda carrier: flash_decode_stage2(
        "flash_decode2_llama", "_fwd_kernel_flash_decode_stage2", "FlashDecode2.llamaKernel", 4, carrier),
    "flash_decode2_phi": lambda carrier: flash_decode_stage2(
        "flash_decode2_phi", "_fwd_kernel_flash_decode_stage2", "FlashDecode2.phiKernel", 3, carrier),
    "token_attn_llama2": token_attn_llama2,
    "token_attn_mistral": lambda carrier: token_attn_v("token_attn_mistral", 3, carrier),
    "token_attn_reduceV": lambda carrier: token_attn_v("token_attn_reduceV", None, carrier),
    "softmax_reducev": softmax_reducev,
    "attention_fwd_triton1": attention_fwd_triton1,
    "attention_score": attention_score,
    "context_attn_nopad": lambda carrier, task="context_attn_nopad": context_attention(task, carrier),
    "context_attn_bloom": lambda carrier, task="context_attn_bloom": context_attention(task, carrier),
    "context_attn_fwd": lambda carrier, task="context_attn_fwd": context_attention(task, carrier),
    "context_attn_llama": lambda carrier, task="context_attn_llama": context_attention(task, carrier),
    "context_attn_mistral": lambda carrier, task="context_attn_mistral": context_attention(task, carrier),
    "flash_attn": flash_attn,
    "triton_attention": triton_attention,
    "attention_fwd_triton3": attention_fwd_triton3,
    "block_sparse_attn": block_sparse_attn,
    "lightning_attention": lightning_attention,
    "parallel_attention": lambda carrier, task="parallel_attention": parallel_forward(task, carrier),
    "parallel_retention_attention": lambda carrier, task="parallel_retention_attention": parallel_forward(
        task, carrier),
    "attention_fwd_triton2": attention_fwd_triton2,
    "attn_fwd_triton": attn_fwd_triton,
    "mixed_sparse_attention": mixed_sparse_attention,
}

# The carrier each registration selects (`Binary64.sourceRoundedAdmits`).
CARRIERS = {
    "attention_kernel": "binary64",
    "attention_kernel_aligned": "binary64",
    "attention_llama": "binary64",
    "attention_forward_triton": "binary64",
    "attn_fwd_causal": "binary64",
    "flash_decode2_llama": "binary64",
    "flash_decode2_phi": "binary64",
    "token_attn_llama2": "binary64",
    "token_attn_mistral": "binary64",
    "token_attn_reduceV": "binary64",
    "softmax_reducev": "binary64",
    "attention_fwd_triton1": "binary64",
    "attention_score": "binary64",
    "context_attn_nopad": "binary64",
    "context_attn_bloom": "binary64",
    "context_attn_fwd": "binary64",
    "context_attn_llama": "binary64",
    "context_attn_mistral": "binary64",
    "flash_attn": "binary64",
    "triton_attention": "binary64",
    "attention_fwd_triton3": "binary64",
    "block_sparse_attn": "binary64",
    "lightning_attention": "binary64",
    "parallel_attention": "binary64",
    "parallel_retention_attention": "binary64",
    "attention_fwd_triton2": "binary64",
    "attn_fwd_triton": "binary64",
    "mixed_sparse_attention": "binary64",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    fixtures = {}
    for task, build in CASES.items():
        fixtures |= build(CARRIERS[task])
    for retention in (False, True):
        for fused in (False, True):
            fixtures |= parallel_backward(retention, fused)
    for inter in (False, True):
        for candidate in (False, True):
            fixtures |= lightning_backward(inter, candidate)
    fixtures |= triton_backward()
    for shifted in (False, True):
        fixtures |= preprocess_attention(shifted)
    for path, expected in fixtures.items():
        if check:
            if not path.is_file() or path.read_bytes() != expected:
                parser.exit(1, f"stale fixture: {path.relative_to(ROOT)}\n")
        else:
            path.write_bytes(expected)


if __name__ == "__main__":
    main()
