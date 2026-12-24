"""Protocol 1 `dist` batch for the project-written (项目自写) Triton-distributed DeepEP kernels K26-K28.

`run` is the per-rank entry. It runs K26 (cached dispatch), K27 (cached notify combine) and
K28 (combine) of `bench/dist/deepep_td/cached_dispatch_combine.py` (pinned by sha256) on two
ranks, with the expert step as the identity. `model` is the pure-Python result of the same
pipeline; the runner takes its routing metadata from it and the judge compares every output
with it. Three controls change what the kernels see, so their outputs must equal the control's
own model and differ from the reference model.
Use `--write` to regenerate batch.json and `--check` (the default) to check it.
"""
import argparse
from hashlib import sha256
import importlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from interp import gen_inputs  # noqa: E402

BATCH_ID = "deepep-td-k26-k28-002"
ENTRY = f"experiments/interp_gpu/batches/{BATCH_ID}/runner.py::run"
SOURCE = "bench/dist/deepep_td/cached_dispatch_combine.py"
RANKS = 2
SEED = 2597260
LAST_HEAD_INIT = 2**25

# Installed Triton-distributed 7908e4ea modules, verified before the source is loaded.
TRITON_DIST_INIT_SHA256 = "96bb780572312b9d03de33d6489a884b5c088f10f4436429135db49d104628f2"
TRITON_DIST_LANG_SHA256 = "ecedee6d11b1d2f0c9732aadcd0181782b17dfe7425a20404e0298eef6a3c6c8"
TRITON_DIST_SHMEM_SHA256 = "ca86144f5d8f1cbc250b90babafbacfe03def4ee5af3c5171484841ea31cb3e3"
TRITON_DIST_LANG_EXTRA_SHA256 = "971541edc203810feb1c75f1963024520ab32e69fb35509814937eb829b83bc9"
TRITON_DIST_CUDA_EXTRA_SHA256 = "b7f4c8303ed6f04523e6f4de4c8367a74c8b79e7ee2342b3402b13716a77359b"
TRITON_DIST_UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"

# (case, tokens, hidden, topk, channels, ring slots, chunk, control)
CASES = [
    ("two_channel", 48, 64, 4, 2, 8, 4, None),
    ("one_channel_ring", 80, 32, 2, 1, 6, 3, None),
    ("two_channel/mask_flip", 48, 64, 4, 2, 8, 4, "mask_flip"),
    ("two_channel/skip_notify_combine", 48, 64, 4, 2, 8, 4, "skip_notify_combine"),
    ("two_channel/zero_combine_input", 48, 64, 4, 2, 8, 4, "zero_combine_input"),
]
# Outputs each control must change; the CPU tests check that its model differs there.
CONTROL_TARGETS = {
    "mask_flip": ("send_head_dispatch", "recv_src_idx", "combined_x"),
    "skip_notify_combine": ("send_head_combine",),
    "zero_combine_input": ("combined_x",),
}


# ---- request ----

def input_spec(name, shape, seed, low, high):
    gen = {"class": "normal", "seed": seed, "low": low, "high": high}
    return dict(name=name, shape=shape, dtype="int8", gen=gen,
                sha256=gen_inputs.generate("int8", shape, gen).sha256())


def output_specs(t, h, k, c):
    r = RANKS
    return [dict(name=name, shape=shape, dtype=dtype) for name, shape, dtype in (
        ("recv_count", [1], "int32"),
        ("recv_x", [r * t, h], "bf16"),
        ("recv_src_idx", [r * t], "int32"),
        ("recv_channel_offset", [r, c], "int32"),
        ("send_head_dispatch", [t, r], "int32"),
        ("send_head_combine", [t, r], "int32"),
        ("combined_x", [t, h], "bf16"),
        ("combined_w", [t, k], "fp32"),
    )]


def test(case_id, t, h, k, c, cap, chunk, control):
    launch = dict(case_id=case_id, rows=["K26", "K27", "K28"], tokens=t, hidden=h, topk=k, channels=c,
                  ring_slots=cap, chunk=chunk, control=control, source_path=SOURCE,
                  source_sha256=sha256((ROOT / SOURCE).read_bytes()).hexdigest())
    return dict(id=case_id, frontend="triton-dist", entry=ENTRY, ledger_rows=["K26", "K27", "K28"],
                launch=launch,
                inputs=[input_spec("x", [RANKS, t, h], SEED, -60, 60),
                        input_spec("mask", [RANKS, t, RANKS], SEED + 1, 0, 1)],
                outputs=output_specs(t, h, k, c), reference={"kind": "none"},
                ranks=RANKS, launcher="triton-dist", repeats=3, timeout_s=600)


def build_batch():
    return dict(
        protocol=1, batch_id=BATCH_ID, mode="dist", supersedes="deepep-td-k26-k28-001",
        requires=dict(sm=90, gpus=RANKS, nodes=1, env="triton-dist", free_memory_per_gpu_gib=2), timeout_s=3600,
        notes=[
            "Owner list 79 item 3c, #2597: project-written (\u9879\u76ee\u81ea\u5199) Triton-distributed kernels for "
            "DeepEP K26 (cached dispatch), K27 (cached notify combine) and K28 (combine). Not upstream "
            "Triton-distributed kernels: the pinned tree 7908e4e has none for these rows (#2674).",
            "Two ranks on one NVLink pair, Triton-distributed 7908e4ea, launcher triton-dist, 3 fresh launches "
            "per test. Shared occupancy, untimed. Free memory needed per GPU: 2 GiB (tensors under 1 MiB; the "
            "rest is CUDA context and NVSHMEM heap).",
            "Each rank runs K26, then K27, then K28 with the identity as the expert. The judge compares every "
            "output with the pure-Python model in runner.py, bit for bit. All values are small integers or "
            "quarters, exact in BF16 and FP32.",
            "Controls: mask_flip gives the kernels a routing mask with token 0 flipped towards the next rank; "
            "skip_notify_combine replaces K27 by a host clear, so send_head is not rewritten; "
            "zero_combine_input gives K28 zero rows. Each must equal its own model and differ from the "
            "reference model. Predicted: all five tests pass.",
            "Empirical evidence for the named shapes only. No proof covers these kernels; the proof waits for "
            "the #2597 approach.",
        ],
        tests=[test(*case) for case in CASES])


def check_launch(launch):
    expected = {t["id"]: t["launch"] for t in build_batch()["tests"]}
    if expected.get(launch.get("case_id")) != launch:
        raise ValueError("source pin or launch mismatch")


# ---- pure-Python model ----

def int8_values(tensor):
    return list(struct.unpack(f"<{len(tensor.data)}b", tensor.data))


def decode_inputs(test):
    """The generated inputs as nested lists: x[s][t][h] and mask[s][t][d]."""
    launch = test["launch"]
    t, h = launch["tokens"], launch["hidden"]
    values = {s["name"]: int8_values(gen_inputs.generate(s["dtype"], s["shape"], s["gen"])) for s in test["inputs"]}
    x = [[values["x"][(s * t + i) * h:(s * t + i + 1) * h] for i in range(t)] for s in range(RANKS)]
    mask = [[values["mask"][(s * t + i) * RANKS:(s * t + i + 1) * RANKS] for i in range(t)] for s in range(RANKS)]
    return x, mask


def kernel_mask(mask, control):
    """The routing mask the kernels see: `mask_flip` flips token 0 towards the next rank."""
    m = [[list(row) for row in rank_rows] for rank_rows in mask]
    if control == "mask_flip":
        for s in range(RANKS):
            m[s][0][(s + 1) % RANKS] ^= 1
    return m


def channel_range(t, c, channel):
    per = (t + c - 1) // c
    start = min(per * channel, t)
    return start, min(start + per, t)


def metadata(m, t, c):
    """send_head after K26, per-rank channel_prefix_matrix [d][c] (inclusive) and rank_prefix_matrix."""
    send_head = [[[-1] * RANKS for _ in range(t)] for _ in range(RANKS)]
    cpm = [[[0] * c for _ in range(RANKS)] for _ in range(RANKS)]
    for s in range(RANKS):
        for d in range(RANKS):
            total = 0
            for channel in range(c):
                lo, hi = channel_range(t, c, channel)
                pos = 0
                for i in range(lo, hi):
                    if m[s][i][d]:
                        send_head[s][i][d] = pos
                        pos += 1
                total += pos
                cpm[s][d][channel] = total
    rpm = [[sum(cpm[k][j][c - 1] for k in range(i + 1)) for j in range(RANKS)] for i in range(RANKS)]
    return send_head, cpm, rpm


def notify_combine(column_heads, t, c):
    """K27 on one rank's send_head [t][d]."""
    out = [list(row) for row in column_heads]
    for channel in range(c):
        lo, hi = channel_range(t, c, channel)
        for d in range(RANKS):
            last = LAST_HEAD_INIT
            for i in range(hi - 1, lo - 1, -1):
                if out[i][d] < 0:
                    out[i][d] = -last - 1
                else:
                    last = out[i][d]
    return out


def weight(token, k):
    return (((token * 7 + k * 3) % 23) - 11) / 4


def combine_weight(held, w):
    """K28's `weight_sum` for one token and lane: it starts at +0.0 (`tl.zeros`) and, in rank order, adds `w` for
    every rank that holds the token and the masked load's `other=0.0` for every other rank. So a token no rank holds
    gives +0.0, not the -0.0 of the bare product `0 * w` that `deepep-td-k26-k28-001` used for a negative `w`."""
    acc = 0.0
    for h in held:
        acc += w if h else 0.0
    return acc


def model(launch, x, mask, control):
    """Per rank, the outputs of the pipeline as flat lists (None marks a cell the kernels leave unwritten)."""
    t, h, k, c = launch["tokens"], launch["hidden"], launch["topk"], launch["channels"]
    m = kernel_mask(mask, control)
    send_head, cpm, rpm = metadata(m, t, c)
    result = []
    for d in range(RANKS):
        rows, offsets = [], [[0] * c for _ in range(RANKS)]
        for s in range(RANKS):
            for channel in range(c):
                offsets[s][channel] = cpm[s][d][channel - 1] if channel else 0
                lo, hi = channel_range(t, c, channel)
                rows += [(s, i) for i in range(lo, hi) if m[s][i][d]]
        pad = RANKS * t - len(rows)
        result.append(dict(
            recv_count=[len(rows)],
            recv_x=[v for s, i in rows for v in x[s][i]] + [None] * (pad * h),
            recv_src_idx=[i for _, i in rows] + [None] * pad,
            recv_channel_offset=[v for row in offsets for v in row],
            send_head_dispatch=[v for row in send_head[d] for v in row]))
    for s in range(RANKS):
        heads = send_head[s] if control == "skip_notify_combine" else notify_combine(send_head[s], t, c)
        count = [sum(m[s][i]) for i in range(t)]
        scale = 0 if control == "zero_combine_input" else 1
        result[s].update(
            send_head_combine=[v for row in heads for v in row],
            combined_x=[count[i] * x[s][i][j] * scale for i in range(t) for j in range(h)],
            combined_w=[combine_weight(m[s][i], weight(i, q)) for i in range(t) for q in range(k)])
    return result


# ---- GPU entry ----

def verify_pinned_module(module, expected_sha256, label):
    """Verify an installed runtime module matches Triton-distributed 7908e4ea."""
    if not isinstance(module, types.ModuleType):
        raise TypeError(f"installed {label} is not a module (got {type(module).__name__})")
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        raise ValueError(f"installed {label} has no __file__ attribute")
    actual = sha256(Path(mod_file).read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"installed {label} differs from Triton-distributed 7908e4ea: "
                         f"expected {expected_sha256}, got {actual}")
    return actual


def load_source(launch):
    """Verify the runtime modules the source imports, then the source itself, then load it."""
    triton_dist = importlib.import_module("triton_dist")
    verify_pinned_module(triton_dist, TRITON_DIST_INIT_SHA256, "triton_dist/__init__.py")
    dl = importlib.import_module("triton_dist.language")
    verify_pinned_module(dl, TRITON_DIST_LANG_SHA256, "triton_dist/language/__init__.py")
    shmem = importlib.import_module("triton_dist.language.extra.libshmem_device")
    verify_pinned_module(shmem, TRITON_DIST_SHMEM_SHA256, "triton_dist/language/extra/libshmem_device.py")
    extra = importlib.import_module("triton_dist.language.extra.language_extra")
    verify_pinned_module(extra, TRITON_DIST_LANG_EXTRA_SHA256, "triton_dist/language/extra/language_extra.py")
    cuda_extra = importlib.import_module("triton_dist.language.extra.cuda.language_extra")
    verify_pinned_module(cuda_extra, TRITON_DIST_CUDA_EXTRA_SHA256,
                         "triton_dist/language/extra/cuda/language_extra.py")
    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, TRITON_DIST_UTILS_SHA256, "triton_dist/utils.py")
    path = ROOT / launch["source_path"]
    if sha256(path.read_bytes()).hexdigest() != launch["source_sha256"]:
        raise ValueError("project-written source differs from its pin")
    spec = importlib.util.spec_from_file_location("deepep_td_k26_k28", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, td_utils


def run(rank, ranks, inputs, outputs, launch):
    """Per-rank gpurun entry: K26, K27 (or the control's host clear), K28."""
    check_launch(launch)
    if ranks != RANKS or rank not in range(RANKS):
        raise ValueError(f"{BATCH_ID} needs {RANKS} ranks, got rank {rank} of {ranks}")
    import torch
    src, td_utils = load_source(launch)
    t, h, k, c = launch["tokens"], launch["hidden"], launch["topk"], launch["channels"]
    cap, chunk, control = launch["ring_slots"], launch["chunk"], launch["control"]
    mask = [[row[:] for row in rank_rows] for rank_rows in inputs["mask"].cpu().tolist()]
    m = kernel_mask(mask, control)
    _, cpm, rpm = metadata(m, t, c)

    group = td_utils.initialize_distributed()
    try:
        if (int(group.rank()), int(group.size())) != (rank, ranks):
            raise ValueError("runtime rank or world size disagrees with the launcher")
        device = inputs["x"].device
        i32 = dict(dtype=torch.int32, device=device)
        x = inputs["x"][rank].to(torch.bfloat16).contiguous()
        is_token_in_rank = torch.tensor(m[rank], dtype=torch.bool, device=device)
        rank_prefix_matrix = torch.tensor(rpm, **i32)
        channel_prefix_matrix = torch.tensor(cpm[rank], **i32)
        shapes = dict(channel_start_offset=((c, ranks), torch.int32), channel_end_offset=((c, ranks), torch.int32),
                      channel_head_idx=((c, ranks), torch.int32), channel_tail_idx=((c, ranks), torch.int32),
                      channel_x_buffers=((c, ranks, cap, h), torch.bfloat16),
                      channel_src_idx_buffers=((c, ranks, cap), torch.int32),
                      channel_topk_weights_buffers=((c, ranks, cap, k), torch.float32))
        buffers = {name: td_utils.nvshmem_create_tensor(shape, dtype) for name, (shape, dtype) in shapes.items()}
        try:
            # Stand-in for K24, which is not part of this batch: clear the queue words on every rank.
            for buffer in buffers.values():
                buffer.zero_()
            torch.cuda.synchronize()
            td_utils.nvshmem_barrier_all_on_stream()
            torch.cuda.synchronize()

            num_recv = rpm[ranks - 1][rank]
            recv_x = torch.empty((num_recv, h), dtype=torch.bfloat16, device=device)
            recv_src_idx = torch.empty((num_recv,), **i32)
            recv_channel_offset = torch.empty((ranks, c), **i32)
            send_head = torch.empty((t, ranks), **i32)
            src.cached_dispatch(rank, x, is_token_in_rank, rank_prefix_matrix, channel_prefix_matrix, recv_x,
                                recv_src_idx, recv_channel_offset, send_head, buffers, chunk, cap)
            torch.cuda.synchronize()
            td_utils.nvshmem_barrier_all_on_stream()
            torch.cuda.synchronize()
            outputs["recv_count"].fill_(num_recv)
            outputs["recv_x"][:num_recv].copy_(recv_x)
            outputs["recv_src_idx"][:num_recv].copy_(recv_src_idx)
            outputs["recv_channel_offset"].copy_(recv_channel_offset)
            outputs["send_head_dispatch"].copy_(send_head)

            if control == "skip_notify_combine":
                buffers["channel_head_idx"].zero_()
                buffers["channel_tail_idx"].zero_()
                torch.cuda.synchronize()
                td_utils.nvshmem_barrier_all_on_stream()
            else:
                src.cached_notify_combine(send_head, buffers, c)
            torch.cuda.synchronize()
            outputs["send_head_combine"].copy_(send_head)

            combine_x = torch.zeros_like(recv_x) if control == "zero_combine_input" else recv_x
            token = recv_src_idx.to(torch.int64)[:, None]
            lane = torch.arange(k, dtype=torch.int64, device=device)[None, :]
            combine_w = ((((token * 7 + lane * 3) % 23) - 11).to(torch.float32) / 4).contiguous()
            combined_x = torch.empty((t, h), dtype=torch.bfloat16, device=device)
            combined_w = torch.empty((t, k), dtype=torch.float32, device=device)
            src.combine(rank, combine_x, combine_w, recv_src_idx, combined_x, combined_w, rank_prefix_matrix,
                        recv_channel_offset, send_head, buffers, chunk, cap)
            torch.cuda.synchronize()
            td_utils.nvshmem_barrier_all_on_stream()
            torch.cuda.synchronize()
            outputs["combined_x"].copy_(combined_x)
            outputs["combined_w"].copy_(combined_w)
        finally:
            for buffer in buffers.values():
                td_utils.nvshmem_free_tensor_sync(buffer)
    finally:
        td_utils.finalize_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    path = HERE / "batch.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(build_batch(), indent=2) + "\n")
    elif json.loads(path.read_text()) != build_batch():
        raise SystemExit("batch.json drift against runner.build_batch()")
    print(BATCH_ID, len(build_batch()["tests"]), "tests")
