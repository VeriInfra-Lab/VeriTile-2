"""Per-rank harness for protocol-1 GPU batch `d4-ring-a21-a22-litmus-001` (Issue #1590).

Exercises isolated and combined litmus tests for the two owner-signed premises
of the D4 ring consumer (`reduce_topk_reduce_scatter_ring_intra_node_kernel` in
`bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py`):

- A21 (`d4_ring_signal_fence_cumulative`): multi-CTA writer (`K = 6`) storing
  disjoint P2P payload slices via `dl.symm_at` + `tl.store`, incrementing a
  local `scope="sys", semantic="acq_rel"` counter, and issuing
  `libshmem_device.fence()` + `libshmem_device.signal_op(..., NVSHMEM_SIGNAL_SET,
  peer)` on the last arriver only (`moe_reduce_rs_fixed.py:724-731`). Paired
  with a negative control matching pinned original `moe_reduce_rs.py:724-730`
  (`semantic="release"` counter and no writer-side `fence()`).
- A22 (`d4_ring_signal_wait_acquire`): reader CTA where thread 0 runs
  `libshmem_device.signal_wait_until(..., NVSHMEM_CMP_EQ, 1)` with no extra
  post-wait system fence (`moe_reduce_rs_fixed.py:688-691`), followed by
  `__syncthreads()` and multi-thread `tl.load` (`moe_utils.py:435`). Paired
  with a strong-reader control inserting `__fence("acq_rel", "sys")` right
  after `signal_wait_until`.
- Combined A21+A22 D4 ring pattern: `K = 6` writer CTAs (`acq_rel` counter +
  last-arriver `fence()` + `signal_op`) paired with `R = 6` reader CTAs
  (`signal_wait_until` + `__syncthreads()` + multi-thread payload loads).

Outputs written by each rank:
- `topology` (`int32[6]`): `[rank, world_size, local_world_size, nnodes, local_rank, device]`
- `config` (`int32[10]`): `[rank, ranks, variant_code, writer_ctas, reader_ctas, block_size,
  n_trials, n_rounds, writer_flags, reader_flags]`
  where `writer_flags = (writer_use_fence << 0) | (writer_counter_acq_rel << 1) |
  (writer_extra_sys_fence << 2)` and `reader_flags = (reader_post_wait_fence << 0)`.
- `stats` (`int64[7]`): `[total_trials_checked, total_cells_checked, stale_trial_count,
  stale_cell_count, stale_init_sentinel_count, other_mismatch_count, warmup_mismatch_count]`
- `first_witness` (`int64[7]`): `[round_idx, trial_idx, cell_idx, writer_cta_idx,
  expected_value, observed_value, initial_sentinel]` (all `-1` if `stale_cell_count == 0`).

Empirical GPU observations only; zero stale observations cannot prove hardware
ordering or discharge A21/A22 without an owner decision.
"""
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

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
WRITE_TAG_BASE = 0x20000000
ROUND_TAG_STRIDE = 0x01000000

VARIANT_SPECS = {
    "a21_fixed": {
        "code": 1,
        "writer_ctas": 6,
        "reader_ctas": 1,
        "writer_counter_acq_rel": True,
        "writer_use_fence": True,
        "writer_extra_sys_fence": False,
        "reader_post_wait_fence": True,
    },
    "a21_no_fence_control": {
        "code": 2,
        "writer_ctas": 6,
        "reader_ctas": 1,
        "writer_counter_acq_rel": False,
        "writer_use_fence": False,
        "writer_extra_sys_fence": False,
        "reader_post_wait_fence": True,
    },
    "a22_no_post_wait_fence": {
        "code": 3,
        "writer_ctas": 1,
        "reader_ctas": 1,
        "writer_counter_acq_rel": True,
        "writer_use_fence": True,
        "writer_extra_sys_fence": True,
        "reader_post_wait_fence": False,
    },
    "a22_with_post_wait_fence_control": {
        "code": 4,
        "writer_ctas": 1,
        "reader_ctas": 1,
        "writer_counter_acq_rel": True,
        "writer_use_fence": True,
        "writer_extra_sys_fence": True,
        "reader_post_wait_fence": True,
    },
    "a21_a22_combined_fixed": {
        "code": 5,
        "writer_ctas": 6,
        "reader_ctas": 6,
        "writer_counter_acq_rel": True,
        "writer_use_fence": True,
        "writer_extra_sys_fence": False,
        "reader_post_wait_fence": False,
    },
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
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        raise ValueError(f"installed {label} has no __file__ attribute")
    return verify_pinned_file(Path(mod_file), expected_sha256, label)


def encode_flags(writer_use_fence, writer_counter_acq_rel, writer_extra_sys_fence, reader_post_wait_fence):
    """Pack writer and reader boolean switches into two deterministic integer bitmasks."""
    writer_flags = (
        (1 if writer_use_fence else 0)
        | ((1 if writer_counter_acq_rel else 0) << 1)
        | ((1 if writer_extra_sys_fence else 0) << 2)
    )
    reader_flags = 1 if reader_post_wait_fence else 0
    return writer_flags, reader_flags


def validate_launch(rank, ranks, launch):
    """Validate rank environment and launch configuration against VARIANT_SPECS."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(f"d4-ring-a21-a22-litmus expects ranks == 2 and rank in (0, 1); got rank={rank}, ranks={ranks}")
    world = int(os.environ["WORLD_SIZE"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != ranks or local_world != ranks or local_rank != rank:
        raise ValueError(
            "d4-ring-a21-a22-litmus requires single-node 2-rank launch with "
            f"WORLD_SIZE==LOCAL_WORLD_SIZE==2 and LOCAL_RANK==RANK "
            f"(got world={world}, local_world={local_world}, local_rank={local_rank}, rank={rank})"
        )

    variant = launch.get("variant")
    if variant not in VARIANT_SPECS:
        raise ValueError(f"unsupported litmus variant {variant!r}; expected one of {sorted(VARIANT_SPECS)}")
    spec = VARIANT_SPECS[variant]

    writer_ctas = int(launch["writer_ctas"])
    reader_ctas = int(launch["reader_ctas"])
    block_size = int(launch["block_size"])
    n_trials = int(launch["n_trials"])
    n_rounds = int(launch["n_rounds"])
    writer_counter_acq_rel = bool(launch["writer_counter_acq_rel"])
    writer_use_fence = bool(launch["writer_use_fence"])
    writer_extra_sys_fence = bool(launch["writer_extra_sys_fence"])
    reader_post_wait_fence = bool(launch["reader_post_wait_fence"])

    expected_flags = (
        spec["writer_ctas"],
        spec["reader_ctas"],
        spec["writer_counter_acq_rel"],
        spec["writer_use_fence"],
        spec["writer_extra_sys_fence"],
        spec["reader_post_wait_fence"],
    )
    actual_flags = (
        writer_ctas,
        reader_ctas,
        writer_counter_acq_rel,
        writer_use_fence,
        writer_extra_sys_fence,
        reader_post_wait_fence,
    )
    if actual_flags != expected_flags:
        raise ValueError(
            f"launch parameters for variant {variant!r} disagree with VARIANT_SPECS: "
            f"got {actual_flags}, expected {expected_flags}"
        )
    if block_size != 128:
        raise ValueError(f"block_size must be 128 (4 warps x 32 threads), got {block_size}")
    if n_trials < 1 or n_rounds < 2 or (n_rounds % 2) != 0:
        raise ValueError(f"n_trials must be >= 1 and n_rounds an even integer >= 2; got {n_trials}, {n_rounds}")
    if writer_ctas < 1 or reader_ctas < 1 or (writer_ctas % reader_ctas) != 0:
        raise ValueError(f"reader_ctas ({reader_ctas}) must divide writer_ctas ({writer_ctas})")
    if n_trials * writer_ctas * block_size >= ROUND_TAG_STRIDE:
        raise ValueError("n_trials * writer_ctas * block_size exceeds ROUND_TAG_STRIDE; tag collision risk")
    if WRITE_TAG_BASE + n_rounds * ROUND_TAG_STRIDE >= 0x7FFFFFFF:
        raise ValueError("n_rounds too large for signed int32 payload tags")

    return {
        "variant": variant,
        "variant_code": spec["code"],
        "writer_ctas": writer_ctas,
        "reader_ctas": reader_ctas,
        "block_size": block_size,
        "n_trials": n_trials,
        "n_rounds": n_rounds,
        "writer_counter_acq_rel": writer_counter_acq_rel,
        "writer_use_fence": writer_use_fence,
        "writer_extra_sys_fence": writer_extra_sys_fence,
        "reader_post_wait_fence": reader_post_wait_fence,
    }


def load_kernels_module():
    """Import sibling `kernels.py` lazily so CPU-only imports of `harness.py` need no Triton."""
    mod_name = "d4_ring_a21_a22_litmus_001_kernels"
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
    print(f"d4-ring-a21-a22-litmus rank {rank}: {text}", flush=True)


def run(rank, ranks, inputs, outputs, launch):
    """Execute one D4 ring A21/A22 litmus test case on a 2-GPU NVLink pair."""
    verify_pinned_sources()
    cfg = validate_launch(rank, ranks, launch)

    import torch
    import triton_dist.utils as td_utils

    verify_pinned_module(td_utils, TRITON_DIST_UTILS_SHA256, "triton_dist/utils.py")
    NVSHMEM_SIGNAL_DTYPE = td_utils.NVSHMEM_SIGNAL_DTYPE
    finalize_distributed = td_utils.finalize_distributed
    initialize_distributed = td_utils.initialize_distributed
    nvshmem_barrier_all_on_stream = td_utils.nvshmem_barrier_all_on_stream
    nvshmem_create_tensor = td_utils.nvshmem_create_tensor
    nvshmem_free_tensor_sync = td_utils.nvshmem_free_tensor_sync

    kernels = load_kernels_module()

    writer_ctas = cfg["writer_ctas"]
    reader_ctas = cfg["reader_ctas"]
    block_size = cfg["block_size"]
    n_trials = cfg["n_trials"]
    n_rounds = cfg["n_rounds"]
    total_cells = writer_ctas * block_size
    writer_flags, reader_flags = encode_flags(
        cfg["writer_use_fence"],
        cfg["writer_counter_acq_rel"],
        cfg["writer_extra_sys_fence"],
        cfg["reader_post_wait_fence"],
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
            n_trials,
            n_rounds,
            writer_flags,
            reader_flags,
        ]
        outputs["topology"].copy_(torch.tensor(topology_vals, dtype=torch.int32, device=device))
        outputs["config"].copy_(torch.tensor(config_vals, dtype=torch.int32, device=device))

        _say(
            rank,
            f"variant={cfg['variant']} writer_ctas={writer_ctas} reader_ctas={reader_ctas} "
            f"block_size={block_size} n_trials={n_trials} n_rounds={n_rounds} "
            f"writer_flags={writer_flags} reader_flags={reader_flags} device={device_idx}",
        )

        symm_payload = nvshmem_create_tensor((n_trials, total_cells), torch.int32)
        allocated_symm.append(symm_payload)
        symm_signal = nvshmem_create_tensor((n_trials,), NVSHMEM_SIGNAL_DTYPE)
        allocated_symm.append(symm_signal)
        symm_ready = nvshmem_create_tensor((n_trials,), NVSHMEM_SIGNAL_DTYPE)
        allocated_symm.append(symm_ready)

        counter = torch.zeros((n_trials,), dtype=torch.int32, device=device)
        warmup_sink = torch.empty((n_trials, total_cells), dtype=torch.int32, device=device)
        captured = torch.empty((n_trials, total_cells), dtype=torch.int32, device=device)
        flat_offsets = torch.arange(n_trials * total_cells, dtype=torch.int32, device=device).reshape(
            n_trials, total_cells
        )

        peer = 1 - rank
        total_trials_checked = 0
        total_cells_checked = 0
        stale_trial_count = 0
        stale_cell_count = 0
        stale_init_sentinel_count = 0
        other_mismatch_count = 0
        warmup_mismatch_count = 0
        first_witness = [-1, -1, -1, -1, -1, -1, -1]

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
                kernels.d4_litmus_writer_kernel[(writer_ctas,)](
                    symm_payload,
                    symm_signal,
                    symm_ready,
                    counter,
                    peer,
                    write_tag,
                    N_TRIALS=n_trials,
                    TOTAL_CELLS=total_cells,
                    BLOCK_SIZE=block_size,
                    WRITER_COUNTER_ACQ_REL=cfg["writer_counter_acq_rel"],
                    WRITER_USE_FENCE=cfg["writer_use_fence"],
                    WRITER_EXTRA_SYS_FENCE=cfg["writer_extra_sys_fence"],
                    num_warps=4,
                )
            else:
                kernels.d4_litmus_reader_kernel[(reader_ctas,)](
                    symm_payload,
                    symm_signal,
                    symm_ready,
                    counter,
                    warmup_sink,
                    captured,
                    peer,
                    N_TRIALS=n_trials,
                    TOTAL_CELLS=total_cells,
                    BLOCK_SIZE=block_size,
                    N_TILES=writer_ctas,
                    READER_POST_WAIT_FENCE=cfg["reader_post_wait_fence"],
                    num_warps=4,
                )

            nvshmem_barrier_all_on_stream(stream)
            torch.cuda.synchronize()

            if rank != writer_rank:
                warmup_mismatch_count += int((warmup_sink != init_expected).sum().item())
                stale_mask = captured != write_expected
                round_stale_cells = int(stale_mask.sum().item())
                total_trials_checked += n_trials
                total_cells_checked += n_trials * total_cells
                if round_stale_cells > 0:
                    round_stale_trials = int(stale_mask.any(dim=1).sum().item())
                    round_stale_init = int((stale_mask & (captured == init_expected)).sum().item())
                    stale_trial_count += round_stale_trials
                    stale_cell_count += round_stale_cells
                    stale_init_sentinel_count += round_stale_init
                    other_mismatch_count += round_stale_cells - round_stale_init
                    if first_witness[0] == -1:
                        flat_idx = int(stale_mask.reshape(-1).nonzero(as_tuple=False)[0, 0].item())
                        t_idx = flat_idx // total_cells
                        c_idx = flat_idx % total_cells
                        first_witness = [
                            int(round_idx),
                            int(t_idx),
                            int(c_idx),
                            int(c_idx // block_size),
                            int(write_expected[t_idx, c_idx].item()),
                            int(captured[t_idx, c_idx].item()),
                            int(init_expected[t_idx, c_idx].item()),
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
