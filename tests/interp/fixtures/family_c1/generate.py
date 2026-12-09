"""Generate C1 launch specs and tensor fixtures from independent CPU formulas.

Each reference transcribes the selected kernel's arithmetic order in Python.
`R` is the carrier's rounding: `f32` after every FP32 operation for
`source-rounded`, the identity (binary64 arithmetic) for `binary64`. Results
are stored as FP32, which rounds binary64 values once.
"""

import argparse
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.interp.tensorfile import Tensor

NEG_INF = float("-inf")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def exact(value):
    return value


def case(task, function, declaration, grid, constants, args, inputs, outputs, carrier):
    """`args` items: "param" (a buffer of that name), "param=buffer", or (param, value)."""
    files = {}

    def files_for(ports, role):
        descriptors = {}
        for port, (dtype, shape, values) in ports.items():
            assert len(values) == math.prod(shape), (task, port)
            path = HERE / f"{task}-{role}-{port}.tensor"
            code = {"fp32": "f", "int32": "i", "int64": "q"}[dtype]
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
            "source": f"bench/tritonbench_g/{task}/{task}.py::{function}",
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
    files[ROOT / f"experiments/interp_gpu/specs/C1/{task}.json"] = (
        json.dumps(spec, indent=2) + "\n").encode()
    return files


def fp32(shape, values):
    return ("fp32", shape, values)


def int32(shape, values):
    return ("int32", shape, values)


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


CASES = {
    "flash_decode2_llama": lambda carrier: flash_decode_stage2(
        "flash_decode2_llama", "_fwd_kernel_flash_decode_stage2", "FlashDecode2.llamaKernel", 4, carrier),
    "flash_decode2_phi": lambda carrier: flash_decode_stage2(
        "flash_decode2_phi", "_fwd_kernel_flash_decode_stage2", "FlashDecode2.phiKernel", 3, carrier),
    "token_attn_llama2": token_attn_llama2,
    "token_attn_mistral": lambda carrier: token_attn_v("token_attn_mistral", 3, carrier),
    "token_attn_reduceV": lambda carrier: token_attn_v("token_attn_reduceV", None, carrier),
    "softmax_reducev": softmax_reducev,
}

# The carrier each registration selects (`Binary64.sourceRoundedAdmits`).
CARRIERS = {
    "flash_decode2_llama": "binary64",
    "flash_decode2_phi": "binary64",
    "token_attn_llama2": "binary64",
    "token_attn_mistral": "binary64",
    "token_attn_reduceV": "binary64",
    "softmax_reducev": "binary64",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    fixtures = {}
    for task, build in CASES.items():
        fixtures |= build(CARRIERS[task])
    for path, expected in fixtures.items():
        if check:
            if not path.is_file() or path.read_bytes() != expected:
                parser.exit(1, f"stale fixture: {path.relative_to(ROOT)}\n")
        else:
            path.write_bytes(expected)


if __name__ == "__main__":
    main()
