"""Per-rank harness for protocol-1 GPU batch `d4-ring-a21-a22-litmus-002` (Issue #2440).

Follow-up (`#974`, `#1998`, `#2053`, owner list 45 item 16) to
`d4-ring-a21-a22-litmus-001`, whose negative control (`a21_cumulative_fence/no_fence_control`)
returned `observed_consistent` (0 stale reads in 12,288 trials of 3 KiB
contiguous payloads across 6 writer CTAs and 3 repeats) on two H800 GPUs.

This batch increases NVLink P2P reordering sensitivity while applying the
identical high-stress workload to the fenced D4 ring positive control and three
SC-valid negative controls:

- `d4_ring_fenced_positive` (`positive_control`, A21+A22, `moe_reduce_rs_fixed.py:688-731`):
  `32` writer CTAs, `sys acq_rel` counter, last-arriver `libshmem_device.fence()`
  + `libshmem_device.signal_op(..., NVSHMEM_SIGNAL_SET, peer)`, paired with `32`
  reader CTAs running `libshmem_device.signal_wait_until` + `__syncthreads()`.
- `d4_ring_unfenced_negative` (`negative_control`, A21, `moe_reduce_rs.py:724-730`):
  identical stress workload, `sys release` counter, NO `libshmem_device.fence()`,
  `libshmem_device.signal_op`, paired with `signal_wait_until` + `__syncthreads()`.
- `d4_ring_relaxed_signal_negative` (`negative_control`, A21+A22):
  identical stress workload, `gpu relaxed` counter, NO `libshmem_device.fence()`,
  relaxed P2P signal store `st(..., scope="sys", semantic="relaxed")`, paired
  with `signal_wait_until` + `__syncthreads()`.
- `d4_ring_relaxed_both_negative` (`negative_control`, A21+A22):
  identical stress workload, `gpu relaxed` counter, NO `libshmem_device.fence()`,
  relaxed P2P signal store, paired with reader relaxed spin-poll
  `while ld(..., scope="sys", semantic="relaxed") != 1:` + `__syncthreads()`.

All 4 tests execute `20` fresh 2-rank repeats x `8` alternating-direction rounds
(`0->1` on even rounds, `1->0` on odd rounds) x `256` distinct non-reused trials
per round x `16` strided 4-MiB-spaced segments x `32` CTAs x `128` `int32` cells
(`40,960` handoff trials and `2,684,354,560` cells checked per test; `64 MiB`
symmetric payload buffer per rank).

Outputs written by each rank:
- `topology` (`int32[6]`): `[rank, world_size, local_world_size, nnodes, local_rank, device]`
- `config` (`int32[14]`): `[rank, ranks, variant_code, writer_ctas, reader_ctas,
  block_size, n_segments, n_trials, n_rounds, window_stride, cta_stride,
  seg_order_stride, writer_flags, reader_flags]`
- `stats` (`int64[7]`): `[total_trials_checked, total_cells_checked, stale_trial_count,
  stale_cell_count, stale_init_sentinel_count, other_mismatch_count, warmup_mismatch_count]`
- `first_witness` (`int64[8]`): `[round_idx, trial_idx, seg_idx, writer_cta_idx,
  flat_idx, expected_value, observed_value, initial_sentinel]` (all `-1` if `stale_cell_count == 0`).

Empirical GPU observations only; zero stale observations on the positive control
cannot prove hardware ordering or discharge/narrow A21 or A22 without an owner
decision.
"""
from hashlib import sha256
import importlib
import importlib.util
from math import gcd
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

BATCH_ID = "d4-ring-a21-a22-litmus-002"
ENTRY = "experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-002/harness.py::run"

MOE_REDUCE_RS_FIXED_REL = Path("bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py")
MOE_REDUCE_RS_FIXED_SHA256 = "50b26519e1fc042b02df69b9f79e99977c92cc2071c9c13bb9b21a88733efa79"

MOE_REDUCE_RS_ORIG_REL = Path("bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py")
MOE_REDUCE_RS_ORIG_SHA256 = "7b85b48a923a55ca2215c253833969dd139fa019831adc6ffa4705124eae7333"

MOE_UTILS_REL = Path("bench/dist/moe/moe_reduce_rs/moe_utils.py")
MOE_UTILS_SHA256 = "d493cce28c3df4d50935f932b3cd799a9d5a867ebf6457a1e2ade4645c4d7d4b"

PINNED_SOURCES = (
    ("moe_reduce_rs_fixed.py", MOE_REDUCE_RS_FIXED_REL, MOE_REDUCE_RS_FIXED_SHA256),
    ("moe_reduce_rs.py", MOE_REDUCE_RS_ORIG_REL, MOE_REDUCE_RS_ORIG_SHA256),
    ("moe_utils.py", MOE_UTILS_REL, MOE_UTILS_SHA256),
)

TRITON_DIST_UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"

INIT_TAG_BASE = 0x10000000
WRITE_TAG_BASE = 0x30000000
ROUND_TAG_STRIDE = 0x02000000

DEFAULT_WRITER_CTAS = 32
DEFAULT_READER_CTAS = 32
DEFAULT_BLOCK_SIZE = 128
DEFAULT_N_SEGMENTS = 16
DEFAULT_N_TRIALS = 256
DEFAULT_N_ROUNDS = 8
DEFAULT_WINDOW_STRIDE = 17
DEFAULT_CTA_STRIDE = 7
DEFAULT_SEG_ORDER_STRIDE = 5
DEFAULT_REPEATS = 20
DEFAULT_TIMEOUT_S = 1200

COUNTER_MODE_GPU_RELAXED = 0
COUNTER_MODE_SYS_RELEASE = 1
COUNTER_MODE_SYS_ACQ_REL = 2

VARIANT_SPECS = {
    "d4_ring_fenced_positive": {
        "code": 1,
        "role": "positive_control",
        "assumptions": ["A21", "A22"],
        "source_ref": "moe_reduce_rs_fixed.py:688-731",
        "writer_kernel": "d4_ring_fenced_positive_writer_kernel",
        "reader_kernel": "d4_ring_signal_wait_reader_kernel",
        "writer_use_fence": True,
        "writer_counter_mode": COUNTER_MODE_SYS_ACQ_REL,
        "writer_signal_relaxed": False,
        "reader_wait_relaxed": False,
    },
    "d4_ring_unfenced_negative": {
        "code": 2,
        "role": "negative_control",
        "assumptions": ["A21"],
        "source_ref": "moe_reduce_rs.py:724-730",
        "writer_kernel": "d4_ring_unfenced_negative_writer_kernel",
        "reader_kernel": "d4_ring_signal_wait_reader_kernel",
        "writer_use_fence": False,
        "writer_counter_mode": COUNTER_MODE_SYS_RELEASE,
        "writer_signal_relaxed": False,
        "reader_wait_relaxed": False,
    },
    "d4_ring_relaxed_signal_negative": {
        "code": 3,
        "role": "negative_control",
        "assumptions": ["A21", "A22"],
        "source_ref": "moe_reduce_rs.py:724-730 (gpu relaxed counter + sys relaxed peer signal)",
        "writer_kernel": "d4_ring_relaxed_signal_negative_writer_kernel",
        "reader_kernel": "d4_ring_signal_wait_reader_kernel",
        "writer_use_fence": False,
        "writer_counter_mode": COUNTER_MODE_GPU_RELAXED,
        "writer_signal_relaxed": True,
        "reader_wait_relaxed": False,
    },
    "d4_ring_relaxed_both_negative": {
        "code": 4,
        "role": "negative_control",
        "assumptions": ["A21", "A22"],
        "source_ref": "moe_reduce_rs.py:724-730 (relaxed writer signal + relaxed reader poll)",
        "writer_kernel": "d4_ring_relaxed_signal_negative_writer_kernel",
        "reader_kernel": "d4_ring_relaxed_poll_reader_kernel",
        "writer_use_fence": False,
        "writer_counter_mode": COUNTER_MODE_GPU_RELAXED,
        "writer_signal_relaxed": True,
        "reader_wait_relaxed": True,
    },
}

TEST_ORDER = (
    "d4_ring_fenced_positive",
    "d4_ring_unfenced_negative",
    "d4_ring_relaxed_signal_negative",
    "d4_ring_relaxed_both_negative",
)


def outputs_schema():
    """Return the canonical protocol-1 output tensor specifications for each test."""
    return [
        {"name": "topology", "dtype": "int32", "shape": [6], "sentinel": "0x80000000"},
        {"name": "config", "dtype": "int32", "shape": [14], "sentinel": "0x80000000"},
        {"name": "stats", "dtype": "int64", "shape": [7], "sentinel": "0x7fffffffffffffff"},
        {"name": "first_witness", "dtype": "int64", "shape": [8], "sentinel": "0x7fffffffffffffff"},
    ]


def request():
    """Construct the canonical protocol-1 `d4-ring-a21-a22-litmus-002` batch request dictionary."""
    tests = []
    for tid in TEST_ORDER:
        spec = VARIANT_SPECS[tid]
        tests.append({
            "id": tid,
            "frontend": "triton-dist",
            "entry": ENTRY,
            "launch": {
                "variant": tid,
                "role": spec["role"],
                "assumptions": list(spec["assumptions"]),
                "source_ref": spec["source_ref"],
                "writer_ctas": DEFAULT_WRITER_CTAS,
                "reader_ctas": DEFAULT_READER_CTAS,
                "block_size": DEFAULT_BLOCK_SIZE,
                "n_segments": DEFAULT_N_SEGMENTS,
                "n_trials": DEFAULT_N_TRIALS,
                "n_rounds": DEFAULT_N_ROUNDS,
                "window_stride": DEFAULT_WINDOW_STRIDE,
                "cta_stride": DEFAULT_CTA_STRIDE,
                "seg_order_stride": DEFAULT_SEG_ORDER_STRIDE,
                "writer_use_fence": spec["writer_use_fence"],
                "writer_counter_mode": spec["writer_counter_mode"],
                "writer_signal_relaxed": spec["writer_signal_relaxed"],
                "reader_wait_relaxed": spec["reader_wait_relaxed"],
            },
            "inputs": [],
            "outputs": outputs_schema(),
            "reference": {"kind": "none"},
            "ranks": 2,
            "launcher": "triton-dist",
            "repeats": DEFAULT_REPEATS,
        })

    return {
        "protocol": 1,
        "batch_id": BATCH_ID,
        "mode": "dist",
        "supersedes": None,
        "requires": {
            "sm": 90,
            "gpus": 2,
            "nodes": 1,
            "env": "triton-dist",
        },
        "timeout_s": DEFAULT_TIMEOUT_S,
        "notes": [
            "Issue #2440 (#974 follow-up, owner list 45 item 16): high-sensitivity D4 ring A21/A22 GPU litmus batch following d4-ring-a21-a22-litmus-001 (#1998 / #2053), whose negative control returned observed_consistent on two H800 GPUs.",
            "Runs on one idle NVLink pair of two H800 (sm_90) GPUs (nodes=1, gpus=2, env=triton-dist at 7908e4ea) with 20 fresh 2-rank repeats per test case. Each repeat executes 8 alternating-direction rounds (0->1 and 1->0) x 256 non-reused trials x 16 distant strided 4-MiB-spaced segments x 32 CTAs x 128 int32 cells (40,960 handoff trials and 2,684,354,560 cells checked per test; 64 MiB symmetric payload buffer per rank).",
            "d4_ring_fenced_positive is the positive control matching moe_reduce_rs_fixed.py:688-731 (A21+A22): 32 writer CTAs, sys acq_rel counter, last-arriver libshmem_device.fence() + libshmem_device.signal_op, paired with 32 reader CTAs using signal_wait_until + __syncthreads().",
            "Three SC-valid high-sensitivity negative controls run the identical strided multi-segment payload workload while stripping synchronization layers: d4_ring_unfenced_negative (pinned original moe_reduce_rs.py:724-730: sys release counter, no writer fence, signal_op), d4_ring_relaxed_signal_negative (gpu relaxed counter, no writer fence, relaxed sys peer store for signal), and d4_ring_relaxed_both_negative (relaxed writer signal + relaxed sys spin-poll on reader).",
            "Sensitivity-gated offline judge (experiments/interp_gpu/batches/d4-ring-a21-a22-litmus-002/judge.py): distinguishes sensitive_confirmed (positive control 0 stale reads and >= 1 negative control stale read), insensitive_negative_control (positive control 0 stale reads and all negative controls 0 stale reads: explicitly flagged as not sensitive / cannot discharge or narrow A21/A22), positive_control_violation (positive control >= 1 stale read: #1709 candidate), and error/inconclusive on compile/runtime/short-repeat/sentinel/protocol failures.",
            "Empirical GPU observation only: zero stale observations on the positive control cannot prove hardware ordering and cannot discharge or narrow A21 or A22 without an owner decision, even when sensitivity is confirmed.",
        ],
        "tests": tests,
    }


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 digest of a pinned repository source file."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"pinned {label} file is missing")
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"pinned {label} SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    return actual


def verify_pinned_sources(root=ROOT):
    """Verify pinned SHA-256 digests for D4 fixed, original, and moe_utils sources."""
    base = Path(root)
    digests = {}
    for label, rel, expected in PINNED_SOURCES:
        digests[label] = verify_pinned_file(base / rel, expected, label)
    return digests


def verify_pinned_module(module, expected_sha256, label):
    """Verify an installed Python module's source file matches its pinned SHA-256."""
    if not isinstance(module, types.ModuleType):
        raise TypeError(f"installed {label} is not a module (got {type(module).__name__})")
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        raise ValueError(f"installed {label} has no __file__ attribute")
    actual = sha256(Path(mod_file).read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"installed {label} differs from Triton-distributed 7908e4ea: "
            f"expected {expected_sha256}, got {actual}"
        )
    return actual


def encode_flags(writer_use_fence, writer_counter_mode, writer_signal_relaxed, reader_wait_relaxed):
    """Pack writer and reader synchronization switches into two deterministic integer bitmasks."""
    writer_flags = (
        (1 if writer_use_fence else 0)
        | ((int(writer_counter_mode) & 0x3) << 1)
        | ((1 if writer_signal_relaxed else 0) << 3)
    )
    reader_flags = 1 if reader_wait_relaxed else 0
    return writer_flags, reader_flags


def encode_flat_index(
    trial,
    step,
    pid,
    lane,
    *,
    n_trials,
    n_segments,
    writer_ctas,
    block_size,
    window_stride,
    cta_stride,
    seg_order_stride,
):
    """Compute the exact flat payload index written by `(trial, step, pid, lane)`."""
    seg = ((step + pid) * seg_order_stride) % n_segments
    slot_t = (trial + seg * window_stride) % n_trials
    cta_slot = (pid + seg * cta_stride + trial) % writer_ctas
    return ((seg * n_trials + slot_t) * writer_ctas + cta_slot) * block_size + lane


def decode_flat_index(
    flat_idx,
    *,
    n_trials,
    n_segments,
    writer_ctas,
    block_size,
    window_stride,
    cta_stride,
):
    """Invert a flat payload index back to `(trial_idx, seg_idx, writer_cta_idx, lane)`."""
    cells_per_slot = writer_ctas * block_size
    cells_per_seg = n_trials * cells_per_slot
    seg_idx = flat_idx // cells_per_seg
    rem = flat_idx % cells_per_seg
    slot_t = rem // cells_per_slot
    rem2 = rem % cells_per_slot
    cta_slot = rem2 // block_size
    lane = rem2 % block_size
    trial_idx = (slot_t - seg_idx * window_stride) % n_trials
    writer_cta_idx = (cta_slot - seg_idx * cta_stride - trial_idx) % writer_ctas
    return int(trial_idx), int(seg_idx), int(writer_cta_idx), int(lane)


def count_stale_trials(stale_seg_slot_rows, n_trials, window_stride):
    """Count distinct `trial` indices with >= 1 stale cell from a `(n_segments, n_trials)` bool matrix."""
    stale_trials = set()
    for seg_idx, row in enumerate(stale_seg_slot_rows):
        for slot_t, is_stale in enumerate(row):
            if is_stale:
                stale_trials.add((slot_t - seg_idx * window_stride) % n_trials)
    return len(stale_trials)


def validate_launch(rank, ranks, launch):
    """Validate rank environment and launch configuration against VARIANT_SPECS."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(
            f"{BATCH_ID} expects ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}"
        )
    world = int(os.environ["WORLD_SIZE"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != ranks or local_world != ranks or local_rank != rank:
        raise ValueError(
            f"{BATCH_ID} requires single-node 2-rank launch with "
            f"WORLD_SIZE==LOCAL_WORLD_SIZE==2 and LOCAL_RANK==RANK "
            f"(got world={world}, local_world={local_world}, local_rank={local_rank}, rank={rank})"
        )

    variant = launch.get("variant")
    if variant not in VARIANT_SPECS:
        raise ValueError(
            f"unsupported litmus variant {variant!r}; expected one of {sorted(VARIANT_SPECS)}"
        )
    spec = VARIANT_SPECS[variant]

    writer_ctas = int(launch["writer_ctas"])
    reader_ctas = int(launch["reader_ctas"])
    block_size = int(launch["block_size"])
    n_segments = int(launch["n_segments"])
    n_trials = int(launch["n_trials"])
    n_rounds = int(launch["n_rounds"])
    window_stride = int(launch["window_stride"])
    cta_stride = int(launch["cta_stride"])
    seg_order_stride = int(launch["seg_order_stride"])
    writer_use_fence = bool(launch["writer_use_fence"])
    writer_counter_mode = int(launch["writer_counter_mode"])
    writer_signal_relaxed = bool(launch["writer_signal_relaxed"])
    reader_wait_relaxed = bool(launch["reader_wait_relaxed"])

    expected_sync = (
        spec["writer_use_fence"],
        spec["writer_counter_mode"],
        spec["writer_signal_relaxed"],
        spec["reader_wait_relaxed"],
    )
    actual_sync = (
        writer_use_fence,
        writer_counter_mode,
        writer_signal_relaxed,
        reader_wait_relaxed,
    )
    if actual_sync != expected_sync:
        raise ValueError(
            f"launch synchronization parameters for variant {variant!r} disagree with VARIANT_SPECS: "
            f"got {actual_sync}, expected {expected_sync}"
        )
    if writer_ctas < 2 or reader_ctas != writer_ctas:
        raise ValueError(
            f"writer_ctas and reader_ctas must match and be >= 2; got {writer_ctas}, {reader_ctas}"
        )
    if block_size < 1 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of two; got {block_size}")
    if n_segments < 2 or n_trials < 2:
        raise ValueError(f"n_segments and n_trials must be >= 2; got {n_segments}, {n_trials}")
    if n_rounds < 2 or (n_rounds % 2) != 0:
        raise ValueError(f"n_rounds must be an even integer >= 2; got {n_rounds}")
    if gcd(window_stride, n_trials) != 1:
        raise ValueError(
            f"window_stride ({window_stride}) must be coprime to n_trials ({n_trials})"
        )
    if gcd(cta_stride, writer_ctas) != 1:
        raise ValueError(
            f"cta_stride ({cta_stride}) must be coprime to writer_ctas ({writer_ctas})"
        )
    if gcd(seg_order_stride, n_segments) != 1:
        raise ValueError(
            f"seg_order_stride ({seg_order_stride}) must be coprime to n_segments ({n_segments})"
        )
    buf_cells = n_segments * n_trials * writer_ctas * block_size
    if buf_cells >= ROUND_TAG_STRIDE:
        raise ValueError("total buffer cells exceed ROUND_TAG_STRIDE; tag collision risk")
    if WRITE_TAG_BASE + n_rounds * ROUND_TAG_STRIDE >= 0x7FFFFFFF:
        raise ValueError("n_rounds too large for signed int32 payload tags")

    return {
        "variant": variant,
        "variant_code": spec["code"],
        "writer_kernel": spec["writer_kernel"],
        "reader_kernel": spec["reader_kernel"],
        "writer_ctas": writer_ctas,
        "reader_ctas": reader_ctas,
        "block_size": block_size,
        "n_segments": n_segments,
        "n_trials": n_trials,
        "n_rounds": n_rounds,
        "window_stride": window_stride,
        "cta_stride": cta_stride,
        "seg_order_stride": seg_order_stride,
        "writer_use_fence": writer_use_fence,
        "writer_counter_mode": writer_counter_mode,
        "writer_signal_relaxed": writer_signal_relaxed,
        "reader_wait_relaxed": reader_wait_relaxed,
    }


def load_kernels_module():
    """Import sibling `kernels.py` lazily so CPU-only imports of `harness.py` need no Triton."""
    mod_name = "d4_ring_a21_a22_litmus_002_kernels"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = HERE / "kernels.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError("could not load sibling kernels.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


def _say(rank, text):
    print(f"{BATCH_ID} rank {rank}: {text}", flush=True)


def run(rank, ranks, inputs, outputs, launch):
    """Execute one high-sensitivity D4 ring A21/A22 litmus test case on a 2-GPU NVLink pair."""
    del inputs
    verify_pinned_sources()
    cfg = validate_launch(rank, ranks, launch)

    import torch

    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, TRITON_DIST_UTILS_SHA256, "triton_dist/utils.py")
    NVSHMEM_SIGNAL_DTYPE = td_utils.NVSHMEM_SIGNAL_DTYPE
    finalize_distributed = td_utils.finalize_distributed
    initialize_distributed = td_utils.initialize_distributed
    nvshmem_barrier_all_on_stream = td_utils.nvshmem_barrier_all_on_stream
    nvshmem_create_tensor = td_utils.nvshmem_create_tensor
    nvshmem_free_tensor_sync = td_utils.nvshmem_free_tensor_sync

    kernels = load_kernels_module()
    writer_kernel = getattr(kernels, cfg["writer_kernel"])
    reader_kernel = getattr(kernels, cfg["reader_kernel"])

    writer_ctas = cfg["writer_ctas"]
    reader_ctas = cfg["reader_ctas"]
    block_size = cfg["block_size"]
    n_segments = cfg["n_segments"]
    n_trials = cfg["n_trials"]
    n_rounds = cfg["n_rounds"]
    window_stride = cfg["window_stride"]
    cta_stride = cfg["cta_stride"]
    seg_order_stride = cfg["seg_order_stride"]
    buf_shape = (n_segments, n_trials, writer_ctas, block_size)
    buf_cells = n_segments * n_trials * writer_ctas * block_size

    writer_flags, reader_flags = encode_flags(
        cfg["writer_use_fence"],
        cfg["writer_counter_mode"],
        cfg["writer_signal_relaxed"],
        cfg["reader_wait_relaxed"],
    )

    group = initialize_distributed()
    allocated_symm = []
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise RuntimeError(
                f"distributed group rank/size {(group.rank(), group.size())} != {(rank, ranks)}"
            )
        world = int(os.environ["WORLD_SIZE"])
        local_world = int(os.environ["LOCAL_WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        device_idx = int(torch.cuda.current_device())
        device = outputs["stats"].device

        topology_vals = [rank, world, local_world, world // local_world, local_rank, device_idx]
        config_vals = [
            rank,
            ranks,
            cfg["variant_code"],
            writer_ctas,
            reader_ctas,
            block_size,
            n_segments,
            n_trials,
            n_rounds,
            window_stride,
            cta_stride,
            seg_order_stride,
            writer_flags,
            reader_flags,
        ]
        outputs["topology"].copy_(torch.tensor(topology_vals, dtype=torch.int32, device=device))
        outputs["config"].copy_(torch.tensor(config_vals, dtype=torch.int32, device=device))

        _say(
            rank,
            f"variant={cfg['variant']} writer_ctas={writer_ctas} reader_ctas={reader_ctas} "
            f"block_size={block_size} n_segments={n_segments} n_trials={n_trials} "
            f"n_rounds={n_rounds} strides=({window_stride},{cta_stride},{seg_order_stride}) "
            f"writer_flags={writer_flags} reader_flags={reader_flags} device={device_idx}",
        )

        symm_payload = nvshmem_create_tensor(buf_shape, torch.int32)
        allocated_symm.append(symm_payload)
        symm_signal = nvshmem_create_tensor((n_trials,), NVSHMEM_SIGNAL_DTYPE)
        allocated_symm.append(symm_signal)
        symm_ready = nvshmem_create_tensor((n_trials,), NVSHMEM_SIGNAL_DTYPE)
        allocated_symm.append(symm_ready)

        counter = torch.zeros((n_trials,), dtype=torch.int32, device=device)
        warmup_sink = torch.empty(buf_shape, dtype=torch.int32, device=device)
        captured = torch.empty(buf_shape, dtype=torch.int32, device=device)
        flat_offsets = torch.arange(buf_cells, dtype=torch.int32, device=device).reshape(*buf_shape)

        peer = 1 - rank
        total_trials_checked = 0
        total_cells_checked = 0
        stale_trial_count = 0
        stale_cell_count = 0
        stale_init_sentinel_count = 0
        other_mismatch_count = 0
        warmup_mismatch_count = 0
        first_witness = [-1, -1, -1, -1, -1, -1, -1, -1]

        stream = torch.cuda.current_stream()

        for round_idx in range(n_rounds):
            writer_rank = round_idx % 2
            init_tag = INIT_TAG_BASE + round_idx * ROUND_TAG_STRIDE
            write_tag = WRITE_TAG_BASE + round_idx * ROUND_TAG_STRIDE
            init_expected = flat_offsets + init_tag
            write_expected = flat_offsets + write_tag

            symm_payload.copy_(init_expected)
            symm_signal.zero_()
            symm_ready.zero_()
            counter.zero_()
            warmup_sink.fill_(-1)
            captured.fill_(-1)
            nvshmem_barrier_all_on_stream(stream)

            if rank == writer_rank:
                writer_kernel[(writer_ctas,)](
                    symm_payload,
                    symm_signal,
                    symm_ready,
                    counter,
                    peer,
                    write_tag,
                    N_TRIALS=n_trials,
                    N_SEGMENTS=n_segments,
                    WRITER_CTAS=writer_ctas,
                    BLOCK_SIZE=block_size,
                    WINDOW_STRIDE=window_stride,
                    CTA_STRIDE=cta_stride,
                    SEG_ORDER_STRIDE=seg_order_stride,
                    num_warps=4,
                )
            else:
                reader_kernel[(reader_ctas,)](
                    symm_payload,
                    symm_signal,
                    symm_ready,
                    counter,
                    warmup_sink,
                    captured,
                    peer,
                    N_TRIALS=n_trials,
                    N_SEGMENTS=n_segments,
                    WRITER_CTAS=writer_ctas,
                    BLOCK_SIZE=block_size,
                    WINDOW_STRIDE=window_stride,
                    CTA_STRIDE=cta_stride,
                    SEG_ORDER_STRIDE=seg_order_stride,
                    num_warps=4,
                )

            nvshmem_barrier_all_on_stream(stream)
            torch.cuda.synchronize()

            if rank != writer_rank:
                warmup_mismatch_count += int((warmup_sink != init_expected).sum().item())
                stale_mask = captured != write_expected
                round_stale_cells = int(stale_mask.sum().item())
                total_trials_checked += n_trials
                total_cells_checked += buf_cells
                if round_stale_cells > 0:
                    stale_seg_slot = stale_mask.any(dim=3).any(dim=2).tolist()
                    round_stale_trials = count_stale_trials(stale_seg_slot, n_trials, window_stride)
                    round_stale_init = int((stale_mask & (captured == init_expected)).sum().item())
                    stale_trial_count += round_stale_trials
                    stale_cell_count += round_stale_cells
                    stale_init_sentinel_count += round_stale_init
                    other_mismatch_count += round_stale_cells - round_stale_init
                    if first_witness[0] == -1:
                        flat_idx = int(stale_mask.reshape(-1).nonzero(as_tuple=False)[0, 0].item())
                        t_idx, seg_idx, w_cta, _lane = decode_flat_index(
                            flat_idx,
                            n_trials=n_trials,
                            n_segments=n_segments,
                            writer_ctas=writer_ctas,
                            block_size=block_size,
                            window_stride=window_stride,
                            cta_stride=cta_stride,
                        )
                        first_witness = [
                            int(round_idx),
                            int(t_idx),
                            int(seg_idx),
                            int(w_cta),
                            int(flat_idx),
                            int(write_expected.reshape(-1)[flat_idx].item()),
                            int(captured.reshape(-1)[flat_idx].item()),
                            int(init_expected.reshape(-1)[flat_idx].item()),
                        ]

        stats_vals = [
            total_trials_checked,
            total_cells_checked,
            stale_trial_count,
            stale_cell_count,
            stale_init_sentinel_count,
            other_mismatch_count,
            warmup_mismatch_count,
        ]
        outputs["stats"].copy_(torch.tensor(stats_vals, dtype=torch.int64, device=device))
        outputs["first_witness"].copy_(torch.tensor(first_witness, dtype=torch.int64, device=device))
        _say(
            rank,
            f"variant={cfg['variant']} trials={total_trials_checked} cells={total_cells_checked} "
            f"stale_trials={stale_trial_count} stale_cells={stale_cell_count} "
            f"stale_init={stale_init_sentinel_count} other_mismatch={other_mismatch_count} "
            f"warmup_mismatch={warmup_mismatch_count} first_witness={first_witness}",
        )
    finally:
        for buf in reversed(allocated_symm):
            nvshmem_free_tensor_sync(buf)
        finalize_distributed()
