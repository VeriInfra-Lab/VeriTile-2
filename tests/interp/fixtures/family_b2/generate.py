"""Generate Family B2 launch specs and tensor fixtures from independent CPU formulas.

Expected values come from the tasks' indexing and prefix-sum meanings written
directly in Python (gather, scatter, transpose, cumulative sums), not from
runner output. Floating inputs are dyadic, so every sum and product below is
exact in FP32 and binary64 alike; decay_cumsum is the one inexact case and
follows its binary64 carrier explicitly.
"""

import argparse
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SPECS = ROOT / "experiments/interp_gpu/specs/B2"
sys.path.insert(0, str(ROOT))
from scripts.interp.tensorfile import Tensor

CODES = {"fp32": "f", "fp16": "e", "fp64": "d", "int32": "i", "int64": "q", "uint8": "B", "bool": "?"}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def count(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def case(task, function, declaration, grid, constants, args, inputs, outputs, carrier="binary64", *, source_task=None):
    """`args` lists runtime arguments in Python order: a buffer name or (name, value)."""
    files = {}

    def files_for(ports, role):
        descriptors = {}
        for port, (dtype, shape, values) in ports.items():
            assert len(values) == count(shape), (task, port)
            path = HERE / f"{task}-{role}-{port}.tensor"
            payload = struct.pack(f"<{len(values)}{CODES[dtype]}", *values)
            files[path] = Tensor(dtype, tuple(shape), payload).to_bytes()
            descriptors[port] = {"dtype": dtype, "shape": shape, "file": path.relative_to(ROOT).as_posix()}
        return descriptors

    input_desc = files_for(inputs, "in")
    output_desc = files_for(outputs, "out")
    spec = {
        "version": 1,
        "kernel": {"name": task, "lean": f"VeriTile.Bench.Repairs.{declaration}",
                   "source": f"bench/tritonbench_g/{source_task or task}/{source_task or task}.py::{function}"},
        "grid": grid,
        "launch": {"carrier": carrier},
        "constexpr": constants,
        "arguments": [{"parameter": a, "buffer": a} if isinstance(a, str)
                      else {"parameter": a[0], "value": a[1]} for a in args],
        "input_classes": [{"class": "boundary", "inputs": input_desc,
                           "expected": {name: d["file"] for name, d in output_desc.items()}}],
        "output_buffers": [{"name": name, "dtype": d["dtype"], "shape": d["shape"]}
                           for name, d in output_desc.items()],
    }
    files[SPECS / f"{task}.json"] = (json.dumps(spec, indent=2) + "\n").encode()
    return files


def fp32(shape, values):
    return ("fp32", shape, [float(v) for v in values])


def ints(dtype, shape, values):
    return (dtype, shape, list(values))


def flatten(rows):
    return [v for row in rows for v in row]


def adam_update_triton():
    lr, wd, beta1, beta2 = 0.125, 0.5, 0.75, 0.5
    p = [1, -2, 0.5, 3, 0.25]
    g = [0.5, 1, -1, 0, 2]
    m = [0.5, -1, 2, 0, 1]  # lane 3 has a zero update, so its sign term vanishes
    new_p, new_m = [], []
    for pi, gi, mi in zip(p, g, m):
        update = (mi - gi) * beta1 + gi
        sign = -lr if update > 0 else lr if update < 0 else 0
        new_p.append(pi * (1 - lr * wd) + sign)
        new_m.append((mi - gi) * beta2 + gi)
    n = len(p)
    return case("adam_update_triton", "update_fn_kernel", "AdamUpdateTriton.sourceKernel", [2],
                {"BLOCK_SIZE": 4},
                ["p_ptr", "grad_ptr", "exp_avg_ptr", ("lr", lr), ("wd", wd), ("beta1", beta1),
                 ("beta2", beta2), ("n_elements", n), ("chunk_elements", n)],
                {"p_ptr": fp32([n], p), "grad_ptr": fp32([n], g), "exp_avg_ptr": fp32([n], m)},
                {"p_ptr": fp32([n], new_p), "exp_avg_ptr": fp32([n], new_m)})


def cache_transform_triton():
    # Gather FP32 cache rows (two floats, eight bytes each) as raw bytes.
    cache_rows = [[1.5, -2], [3, 0.25], [7, -0.5]]
    rows = [2, 0]
    raw = struct.pack("<6f", *flatten(cache_rows))
    row_bytes = 8
    out = b"".join(raw[r * row_bytes:(r + 1) * row_bytes] for r in rows)
    return case("cache_transform_triton", "gather_cache_bytes", "CacheTransform.bodyKernel", [4],
                {"COUNT": len(out), "ROW_BYTES": row_bytes, "START": 0, "BLOCK": 4},
                ["Cache", "Rows", "Output"],
                {"Cache": ints("uint8", [len(raw)], raw), "Rows": ints("int64", [2], rows)},
                {"Output": ints("uint8", [len(out)], out)})


def prefix(values):
    out, total = [], 0
    for v in values:
        total += v
        out.append(total)
    return out


def suffix(values):
    return prefix(values[::-1])[::-1]


def series(bh, t, s):
    """Deterministic dyadic [bh][t][s] values."""
    return [[[((7 * b + 3 * i + 5 * j) % 11 - 5) / 4 for j in range(s)] for i in range(t)]
            for b in range(bh)]


def along_time(x, f):
    return [list(map(list, zip(*[f(list(col)) for col in zip(*plane)]))) for plane in x]


def chunk_cumsum_vector():
    h, t, s = 2, 5, 3
    x = series(h, t, s)
    dense = {"s_s_b": h * t * s, "s_s_h": t * s, "s_s_t": s, "s_s_d": 1}
    constants = {"H": h, **dense, **{k.replace("s_s", "s_z"): v for k, v in dense.items()},
                 "T": t, "S": s, "BT": 4, "BS": 32}
    shape = [1, h, t, s]
    return case("chunk_cumsum_vector", "chunk_global_cumsum_vector_kernel",
                "ChunkCumsumVector.Kernels.sourceKernel", [1, h], constants, ["s", "z"],
                {"s": fp32(shape, flatten(flatten(x)))},
                {"z": fp32(shape, flatten(flatten(along_time(x, prefix))))})


def decay_cumsum():
    b, h, t, bt, bk, dk = 1, 2, 4, 2, 2, 4
    inv_ln2 = 1.44269504  # binary64 carrier: binary64 products and sums, FP32 at the store
    g = series(b * h, t, dk)
    out = []
    for plane in g:
        for start in range(0, t, bt):  # each program restarts the decay at its chunk
            total = [0.0] * dk
            for i in range(start, start + bt):
                total = [acc + v * inv_ln2 for acc, v in zip(total, plane[i])]
                out.extend(total)
    shape = [b, h, t, dk]
    return case("decay_cumsum", "fwd_decay_cumsum", "DecayCumsum.forwardKernel", [dk // bk, t // bt, b * h],
                {"BT": bt, "BK": bk, "DK": dk},
                ["g", "g_o", ("s_qk_h", t * dk), ("s_qk_t", dk), ("s_qk_d", 1), ("B", b), ("H", h),
                 ("T", t), ("scale", 1)],
                {"g": fp32(shape, flatten(flatten(g)))}, {"g_o": fp32(shape, out)})


def decay_secondary():
    # Two chunks per head. Integer powers make exp2 and all stores exact.
    shape = [1, 2, 4, 4]
    size = count(shape)
    def signal(seed):
        return [((i * seed + i // 4) % 11 - 5) / 4 for i in range(size)]

    q, k = signal(3), signal(5)
    g = [(i // 4 + i) % 4 - 2 for i in range(size)]
    dq1, dq2, dk1, dk2 = map(signal, (2, 7, 4, 9))
    data = dict(dq_inner=dq1, dq_inter=dq2, dk_inner=dk1, dk_inter=dk2, q=q, k=k, g=g)
    dims = [("s_qk_h", 16), ("s_qk_t", 4), ("s_qk_d", 1), ("B", 1), ("H", 2),
            ("T", 4), ("scale", 0.5)]
    blocks = {"BT": 2, "BK": 2, "DK": 4}

    def launch(suffix, function, decl, inputs, outputs, extra):
        return case("decay_cumsum_" + suffix, function, "DecayCumsum." + decl,
                    [2, 2, 2], blocks, [*inputs, *extra, *dims],
                    {name: fp32(shape, data[name]) for name in inputs},
                    {name: fp32(shape, values) for name, values in outputs.items()},
                    source_task="decay_cumsum")

    mult = [2.0**v for v in g]
    decay = [2.0**(g[i // 8 * 8 + 4 + i % 4] - v) for i, v in enumerate(g)]
    prepared = {"qg": [x * a * 0.5 for x, a in zip(q, mult)],
                "kg": [x * a for x, a in zip(k, decay)]}
    dq = [x + y * a for x, y, a in zip(dq1, dq2, mult)]
    dk = [x + y * a for x, y, a in zip(dk1, dk2, decay)]
    dg = [a * b - c * d for a, b, c, d in zip(dq, q, dk, k)]
    for i in range(size):
        if i % 8 < 4:
            dg[i] += dg[i + 4]
    return (launch("prepare", "prepare_qg_kg", "prepareKernel", ["q", "k", "g"], prepared, ["qg", "kg"])
            | launch("backward", "bwd_decay_global_cumsum", "backwardKernel", list(data),
                     {"dq_inter": dq, "dk_inter": dk, "dg": dg}, ["dg"]))


def destindex(task, function, declaration, heads, dim, block_dim, block_head, has_dim=True):
    tokens, rows = 2, 3
    k = [[[10 * i + 3 * hh + d + 0.5 for d in range(dim)] for hh in range(heads)] for i in range(tokens)]
    cache = [[[-(100 + 10 * r + 3 * hh + d) for d in range(dim)] for hh in range(heads)] for r in range(rows)]
    dest = [2, 0]  # row 1 is not a destination and keeps its cache value
    result = [list(map(list, row)) for row in cache]
    for i, r in enumerate(dest):
        result[r] = k[i]
    strides = [("stride_k_bs", heads * dim), ("stride_k_h", dim), ("stride_k_d", 1),
               ("stride_o_bs", heads * dim), ("stride_o_h", dim), ("stride_o_d", 1), ("head_num", heads)]
    if has_dim:
        strides.append(("head_dim", dim))
    return case(task, function, declaration, [tokens], {"BLOCK_DMODEL": block_dim, "BLOCK_HEAD": block_head},
                ["K", "Dest_loc", "Out", *strides],
                {"K": fp32([tokens, heads, dim], flatten(flatten(k))),
                 "Dest_loc": ints("int32", [tokens], dest),
                 "Out": fp32([rows, heads, dim], flatten(flatten(cache)))},
                {"Out": fp32([rows, heads, dim], flatten(flatten(result)))})


def embedding_triton_kernel():
    first, last, hidden = 1, 4, 3
    weight = [[1.5, -2, 0.25], [3, 4, -5], [0.5, 6, -7]]  # vocabulary ids 1, 2 and 3
    ids = [1, 3, 0, 2, 4]  # 0 and 4 lie outside [first, last) and give zero rows
    out = flatten(weight[i - first] if first <= i < last else [0.0] * hidden for i in ids)
    return case("embedding_triton_kernel", "embedding_kernel_repaired", "EmbeddingTritonKernel.sourceKernel",
                [1], {"hiden_size": hidden, "BLOCK_DMODEL": 4, "BLOCK_N": 64, "BLOCK_NN": 1},
                ["weight", "input_ids", "out", ("vob_start_id", first), ("vob_end_id", last),
                 ("stride_weight_seq", hidden), ("stride_out_seq", hidden), ("n_ctx", len(ids))],
                {"weight": fp32([3, hidden], flatten(weight)), "input_ids": ints("int32", [len(ids)], ids)},
                {"out": fp32([len(ids), hidden], out)})


def index_select_bwd():
    count_, stride = 3, 2
    source = [1, 2, 3, 4, 5]
    grad = [0.5, -1, 2]
    result = list(source)
    for i, v in enumerate(grad):
        result[i * stride] += v
    return case("index_select_bwd", "index_select_cat_bwd_repaired_kernel", "IndexSelectBwd.sourceKernel",
                [1], {"BLOCK": 4}, ["grad_source_ptr", "grad_output_ptr", ("count", count_), ("stride", stride)],
                {"grad_source_ptr": fp32([5], source), "grad_output_ptr": fp32([count_], grad)},
                {"grad_source_ptr": fp32([5], result)}, "source-rounded")


def index_select_cat():
    source = [[1, 2, 3], [4.5, -5, 6], [7, 8, -9], [0.25, 11, 12]]
    index = [3, 0, 2]
    return case("index_select_cat", "index_select_cat_fwd_kernel_repaired", "IndexSelectCat.sourceKernel",
                [2, 2], {"BLOCK_SIZE_INDEX": 2, "BLOCK_SIZE_COL": 2},
                ["output_ptr", "source_ptr", "index_ptr", ("num_indices", 3), ("num_cols", 3),
                 ("stride0", 3), ("stride1", 1)],
                {"source_ptr": fp32([4, 3], flatten(source)), "index_ptr": ints("int64", [3], index)},
                {"output_ptr": fp32([3, 3], flatten(source[i] for i in index))})


def kcache_copy_triton():
    seqs, n_tokens, heads, hd, x, bs, blocks = 2, 2, 1, 4, 2, 2, 4
    lengths = [3, 4]
    tables = [[0, 3], [1, 2]]
    k = [[[t * 10 + d + 0.5 for d in range(hd)] for _ in range(heads)] for t in range(seqs * n_tokens)]
    shape = [blocks, heads, hd // x, bs, x]
    cache = [-(i + 1.0) for i in range(count(shape))]
    result = list(cache)
    for seq in range(seqs):
        for j in range(n_tokens):  # the last n_tokens positions of each sequence
            token = seq * n_tokens + j
            pos = lengths[seq] - n_tokens + j
            block, slot = tables[seq][pos // bs], pos % bs
            for hh in range(heads):
                for d in range(hd):
                    index = (((block * heads + hh) * (hd // x) + d // x) * bs + slot) * x + d % x
                    result[index] = k[token][hh][d]
    kch = hd * bs
    return case("kcache_copy_triton", "_copy_to_kcache_seqlen_n_kernel_repaired",
                "KcacheCopyTriton.Source.quotedOriginalKernel", [seqs * n_tokens, heads, hd // x],
                {"HEAD_DIM": hd, "KCACHE_X": x},
                ["K", "KCache", "BLOCK_TABLES", "seq_lengths", ("stride_kt", heads * hd), ("stride_kh", hd),
                 ("stride_kd", 1), ("stride_kcb", heads * kch), ("stride_kch", kch), ("stride_kcsplit_x", bs * x),
                 ("stride_kcs", x), ("stride_kcx", 1), ("stride_bts", 2), ("stride_btb", 1),
                 ("block_size", bs), ("n_tokens", n_tokens)],
                {"K": fp32([seqs * n_tokens, heads, hd], flatten(flatten(k))), "KCache": fp32(shape, cache),
                 "BLOCK_TABLES": ints("int32", [seqs, 2], flatten(tables)),
                 "seq_lengths": ints("int32", [seqs], lengths)},
                {"KCache": fp32(shape, result)})


def kv_cache_copy():
    seqs, heads, hd, x, bs, blocks = 2, 1, 4, 2, 2, 3
    lengths = [2, 3]
    tables = [[2, 0], [0, 1]]
    k = [[t * 10 + d + 0.5 for d in range(hd)] for t in range(seqs)]
    v = [[-(t * 10 + d) - 0.25 for d in range(hd)] for t in range(seqs)]
    kshape = [blocks, heads, hd // x, bs, x]
    vshape = [blocks, heads, bs, hd]
    kc = [100.0 + i for i in range(count(kshape))]
    vc = [200.0 + i for i in range(count(vshape))]
    for seq in range(seqs):  # the token appended last, at position length - 1
        pos = lengths[seq] - 1
        block, slot = tables[seq][pos // bs], pos % bs
        for d in range(hd):
            kc[((block * (hd // x) + d // x) * bs + slot) * x + d % x] = k[seq][d]
            vc[(block * bs + slot) * hd + d] = v[seq][d]
    kch, vch = hd * bs, bs * hd
    return case("kv_cache_copy", "_copy_to_kvcache_seqlen1_kernel", "KvCacheCopy.Source.sourceKernel",
                [seqs, heads], {"HEAD_DIM": hd, "KCACHE_X": x},
                ["K", "V", "KCache", "VCache", "BLOCK_TABLES", "context_lengths",
                 ("stride_kt", heads * hd), ("stride_kh", hd), ("stride_kd", 1),
                 ("stride_vt", heads * hd), ("stride_vh", hd), ("stride_vd", 1),
                 ("stride_kcb", heads * kch), ("stride_kch", kch), ("stride_kcsplit_x", bs * x),
                 ("stride_kcs", x), ("stride_kcd", 1), ("stride_vcb", heads * vch), ("stride_vch", vch),
                 ("stride_vcs", hd), ("stride_vcd", 1), ("stride_bts", 2), ("stride_btb", 1),
                 ("block_size", bs)],
                {"K": fp32([seqs, heads, hd], flatten(k)), "V": fp32([seqs, heads, hd], flatten(v)),
                 "KCache": fp32(kshape, [100.0 + i for i in range(count(kshape))]),
                 "VCache": fp32(vshape, [200.0 + i for i in range(count(vshape))]),
                 "BLOCK_TABLES": ints("int32", [seqs, 2], flatten(tables)),
                 "context_lengths": ints("int32", [seqs], lengths)},
                {"KCache": fp32(kshape, kc), "VCache": fp32(vshape, vc)})


def kv_cache_filling():
    dk, dv, rows, cache_rows = 3, 2, 3, 4
    k = [[r * 10 + d + 0.5 for d in range(dk)] for r in range(rows)]
    v = [[-(r * 10 + d) - 0.25 for d in range(dv)] for r in range(rows)]
    kc = [[100.0 + r * dk + d for d in range(dk)] for r in range(cache_rows)]
    vc = [[200.0 + r * dv + d for d in range(dv)] for r in range(cache_rows)]
    src, dst = [2, 0], [3, 1]
    new_kc, new_vc = [list(r) for r in kc], [list(r) for r in vc]
    for s, d in zip(src, dst):
        new_kc[d], new_vc[d] = k[s], v[s]
    # Policy 0 never reads its scale/zero pointers; the source passes the caches there.
    return case("kv_cache_filling", "_fill_rows", "KvCacheFilling.original0Kernel", [len(src)],
                {"DK": dk, "DV": dv, "CK": dk, "CV": dv, "BK": 4, "BV": 2, "POLICY": 0},
                ["K", "V", "KC", "VC", "KSZ", "VSZ", "SRC", "DST"],
                {"K": fp32([rows, dk], flatten(k)), "V": fp32([rows, dv], flatten(v)),
                 "KC": fp32([cache_rows, dk], flatten(kc)), "VC": fp32([cache_rows, dv], flatten(vc)),
                 "KSZ": fp32([1], [0]), "VSZ": fp32([1], [0]),
                 "SRC": ints("int64", [2], src), "DST": ints("int64", [2], dst)},
                {"KC": fp32([cache_rows, dk], flatten(new_kc)), "VC": fp32([cache_rows, dv], flatten(new_vc))},
                "source-rounded")


def masked_select():
    values = [1.5, -2, 3, 4, -0.5]
    mask = [True, False, True, True, False]
    selected = [v for v, m in zip(values, mask) if m]
    return case("masked_select", "masked_select_kernel", "MaskedSelect.sourceForKernel", [2],
                {"BLOCK_SIZE": 4}, ["inp_ptr", "select_mask_ptr", "prefix_sum_ptr", "out_ptr", ("n_elements", 5)],
                {"inp_ptr": fp32([5], values), "select_mask_ptr": ints("bool", [5], mask),
                 "prefix_sum_ptr": ints("int64", [5], prefix(map(int, mask)))},
                {"out_ptr": fp32([len(selected)], selected)})


def matrix_transpose():
    m, d = 2, 4
    matrix = [[1, -2, 0.5, 65504], [2 ** -24, -0.0, 3.25, 1024]]  # FP16 max and min subnormal
    return case("matrix_transpose", "kernel", "MatrixTranspose.sourceKernel", [1], {"SIZE_M": m, "D_HEAD": d},
                ["M", "Out", ("matrix_stridex", d), ("matrix_stridey", 1), ("out_stridex", m), ("out_stridey", 1)],
                {"M": ("fp16", [m, d], flatten(matrix))},
                {"Out": ("fp16", [d, m], flatten(zip(*matrix)))})


def nested_loops_processing():
    rows, cols = 4, 4
    n = rows * cols
    x = list(range(n))
    out = [0] * n
    # Scalar replay of the selected loop nest: 2x2 lanes at row stride `cols`,
    # three loads per inner step, each stored to a lane block advanced by two columns.
    sm, sn = cols, 1
    lanes = [(i, j) for i in range(2) for j in range(2)]
    a = {(i, j): i * sm + j * sn for i, j in lanes}
    c = {(i, j): sm * i + sn * j for i, j in lanes}
    load = lambda offs: {l: x[min(o, n - 1)] if o < n else 0 for l, o in offs.items()}
    def store(vals):
        for l, o in c.items():
            if o < n and (l[0] == 0 or sm > 1 or l[1] == 1):
                out[min(o, n - 1)] = vals[l]
    def advance(offs):
        return {l: o + 2 * sn for l, o in offs.items()}
    for _ in range(2):
        a1 = load(a)
        for _ in range(2):
            a = advance(a)
            a2 = load(a)
            for _ in range(2):
                a = advance(a)
                a3 = load(a)
                for value in (a1, a2, a3):
                    store(value)
                    c = advance(c)
        a = advance(a)
    return case("nested_loops_processing", "nested3_repaired", "NestedLoopsProcessing.Kernels.quotedOriginalKernel",
                [1], {}, ["in_ptr", "out_ptr", ("stride_m", sm), ("stride_n", sn), ("n_elements", n)],
                {"in_ptr": ints("int32", [rows, cols], x), "out_ptr": ints("int32", [rows, cols], [0] * n)},
                {"out_ptr": ints("int32", [rows, cols], out)})


def reversed_cumsum():
    bh, t, s = 2, 5, 3
    x = series(bh, t, s)
    return case("reversed_cumsum", "chunk_global_reversed_cumsum_vector_kernel",
                "ReversedCumsum.Kernels.sourceKernel", [1, bh],
                {"s_s_h": t * s, "s_s_t": s, "s_s_d": 1, "T": t, "S": s, "BT": 4, "BS": 32}, ["s", "z"],
                {"s": fp32([bh, t, s], flatten(flatten(x)))},
                {"z": fp32([bh, t, s], flatten(flatten(along_time(x, suffix))))})


def var_len_copy():
    old_start, length, new_start = [0, 5], [5, 2], [3, 0]
    old = [1.5, -2, 3, 4, 0.25, 6, -7]
    new = [-1.0] * 8
    for os_, ln, ns in zip(old_start, length, new_start):
        new[ns:ns + ln] = old[os_:os_ + ln]
    return case("var_len_copy", "var_len_copy_kernel_triton_repaired", "VarLenCopy.Source.bodyKernel", [2],
                {"BLOCK_SIZE": 4}, ["old_a_start", "old_a_len", "old_a_location", "new_a_start", "new_a_location"],
                {"old_a_start": ints("int32", [2], old_start), "old_a_len": ints("int32", [2], length),
                 "old_a_location": fp32([7], old), "new_a_start": ints("int32", [2], new_start),
                 "new_a_location": fp32([8], [-1.0] * 8)},
                {"new_a_location": fp32([8], new)}, "source-rounded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    fixtures = {}
    for part in (adam_update_triton(), cache_transform_triton(), chunk_cumsum_vector(), decay_cumsum(), decay_secondary(),
                 destindex("destindex_copy", "_copy_heads", "DestindexCopy.sourceKernel", 3, 2, 2, 4),
                 destindex("destindex_copy_kv1", "_fwd_kernel_destindex_copy_kv",
                           "DestindexCopyKv1.sourceKernel", 2, 3, 4, 2),
                 destindex("destindex_copy_kv2", "_fwd_kernel_destindex_copy_kv",
                           "DestindexCopyKv2.sourceKernel", 3, 2, 2, 4, has_dim=False),
                 embedding_triton_kernel(), index_select_bwd(), index_select_cat(), kcache_copy_triton(),
                 kv_cache_copy(), kv_cache_filling(), masked_select(), matrix_transpose(),
                 nested_loops_processing(), reversed_cumsum(), var_len_copy()):
        assert not fixtures.keys() & part.keys()
        fixtures |= part
    for path, expected in fixtures.items():
        if check:
            if not path.is_file() or path.read_bytes() != expected:
                parser.exit(1, f"stale fixture: {path.relative_to(ROOT)}\n")
        else:
            path.write_bytes(expected)
    if check:
        listed = {p for p in HERE.glob("*.tensor")} | {p for p in SPECS.glob("*.json")}
        if extra := sorted(str(p.relative_to(ROOT)) for p in listed - fixtures.keys()):
            parser.exit(1, f"unlisted fixtures: {extra}\n")


if __name__ == "__main__":
    main()
