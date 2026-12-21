"""Per-rank harness for protocol-1 GPU batch `t06-ring-nontma-002` (supersedes `t06-ring-nontma-002` for Issue #2533; original Issue #2495).

Forces K14 (`kernel_ring_reduce_non_tma`, `RS:639`) on `sm_90` by invoking
`ring_reduce_non_tma` directly (`bench/dist/tutorials/T06/reduce_scatter_final.py:76`)
on the Tutorial 06 repaired host (`bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py`).
On `sm_90`, `has_tma()` is true so `ring_reduce` normally dispatches only to
K13 (`kernel_ring_reduce_tma`), leaving K14 without GPU execution coverage.

Each rank:
1. Verifies exact SHA-256 digests of the installed Triton-distributed `7908e4ea`
   modules (`triton_dist.utils`, `triton_dist.kernels.nvidia.common_ops`, and
   `triton_dist.kernels.nvidia.reduce_scatter`) via `importlib.import_module`
   and `verify_pinned_module`, and verifies the pinned repository files
   `06-inter-node-reduce-scatter-fixed.py` and `reduce_scatter_final.py` before
   any attribute lookup or kernel launch.
2. Expands the pinned `int8` band tensor `x_band` (`[-90, 90]`) with a
   deterministic per-band rank-dependent shift in `[-7, +7]` into exact BF16
   values in `[-97, +97]`, so every 2-rank reduction sum lies in `[-194, +194]`
   and is exact in BF16 with zero rounding.
3. Stages the 2-rank intra-node scatter using the repaired T06 host context
   (`create_reduce_scater_2d_ctx`, `get_scatter_bufs_and_signal_for_each_node`,
   `intra_node_scatter`, `barrier_all_on_stream`).
4. Allocates one contiguous 1D BF16 backing buffer of length
   `M_per_rank * N + guard_elems`, initializes the leading output slice with the
   unfilled output sentinel (`0x7fcd`) and the trailing `guard_elems` elements
   with the guard canary `992.0` (`0x4478`), passes the contiguous leading view
   `backing[:elems_per_rank].view(M_per_rank, N)` to `ring_reduce_non_tma` with
   `num_sms=16`, and copies both `output` and `guard` (plus `topology`) to the
   protocol-1 output tensors.
"""
from hashlib import sha256
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[4]

UPSTREAM_COMMIT = "7908e4ea9010bb2238f9f05b28c904fd4b71c60a"

T06_FIXED_PATH = ROOT / "bench/dist/tutorials/T06/06-inter-node-reduce-scatter-fixed.py"
T06_FIXED_SHA256 = "9231acae376314d08fcff940ed69b5bc46d492ebdc008d41068db5a3d85fac01"

T06_RS_FINAL_PATH = ROOT / "bench/dist/tutorials/T06/reduce_scatter_final.py"
T06_RS_FINAL_SHA256 = "495d4abe6df9a3e07e79ec7a1f4649ef6a473fc548f271c35f590194634a069c"

TD_UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"
TD_COMMON_OPS_SHA256 = "a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979"
TD_REDUCE_SCATTER_SHA256 = "3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423"

K14_NUM_WARPS = 32
K14_BLOCK_SIZE = 32 * K14_NUM_WARPS * 8 * 4  # 32768 elements per block
K14_NUM_SMS = 16
GUARD_CANARY_BF16 = 992.0  # exact BF16 0x4478 (distinct from 0.0, [-194, 194], and 0x7fcd sentinel)


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a pinned repository source file before loading it."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"pinned {label} file is missing")
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    return path


def verify_pinned_module(module, expected_sha256, label):
    """Verify an installed runtime module matches Triton-distributed 7908e4ea."""
    if not isinstance(module, types.ModuleType):
        raise TypeError(
            f"installed {label} is not a module (got {type(module).__name__})"
        )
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


def load_pinned_module(path, expected_sha256, module_name, label):
    """Verify SHA-256 and load a pinned repository Python source file by path."""
    verified = verify_pinned_file(path, expected_sha256, label)
    spec = importlib.util.spec_from_file_location(module_name, verified)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not create module spec for {label}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def validate_launch(rank, ranks, launch):
    """Validate single-node 2-rank environment and K14 geometry constraints."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(
            f"t06-ring-nontma-002 expects ranks=2 and rank in (0, 1), got rank={rank}, ranks={ranks}"
        )
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != ranks or local != ranks or local_rank != rank:
        raise ValueError(
            "t06-ring-nontma-002 requires single-node 2-rank launch "
            f"(WORLD_SIZE={world}, LOCAL_WORLD_SIZE={local}, LOCAL_RANK={local_rank}, rank={rank})"
        )
    if launch.get("row") != "K14":
        raise ValueError(f"unexpected launch row {launch.get('row')!r}; expected 'K14'")
    if launch.get("tutorial") != "06":
        raise ValueError(f"unexpected tutorial selector {launch.get('tutorial')!r}; expected '06'")
    case = launch.get("case")
    if case not in ("normal", "boundary"):
        raise ValueError(f"unsupported case {case!r}; expected 'normal' or 'boundary'")

    m = int(launch["M"])
    n = int(launch["N"])
    band_rows = int(launch["band_rows"])
    num_sms = int(launch["num_sms"])
    block_size = int(launch["block_size"])
    guard_elems = int(launch["guard_elems"])

    if m <= 0 or m % ranks != 0 or n <= 0 or band_rows <= 0:
        raise ValueError(f"invalid K14 matrix geometry: M={m}, N={n}, band_rows={band_rows}")
    if num_sms != K14_NUM_SMS:
        raise ValueError(f"K14 batch requires num_sms={K14_NUM_SMS}, got {num_sms}")
    if block_size != K14_BLOCK_SIZE:
        raise ValueError(f"K14 batch requires block_size={K14_BLOCK_SIZE}, got {block_size}")
    if guard_elems < K14_BLOCK_SIZE:
        raise ValueError(
            f"guard_elems={guard_elems} must be >= K14 BLOCK_SIZE={K14_BLOCK_SIZE}"
        )

    m_per_rank = m // ranks
    elems_per_rank = m_per_rank * n
    rem = elems_per_rank % block_size
    if case == "normal" and rem != 0:
        raise ValueError(
            f"normal case requires elems_per_rank % {block_size} == 0, got {elems_per_rank}"
        )
    if case == "boundary" and rem == 0:
        raise ValueError(
            f"boundary case requires masked last block (elems_per_rank % {block_size} != 0), "
            f"got {elems_per_rank}"
        )

    return {
        "case": case,
        "M": m,
        "N": n,
        "M_per_rank": m_per_rank,
        "elems_per_rank": elems_per_rank,
        "band_rows": band_rows,
        "num_sms": num_sms,
        "block_size": block_size,
        "guard_elems": guard_elems,
    }


def record_topology(torch, group, outputs, device):
    """Record `[rank, world_size, local_world_size, nnodes, local_rank, device]`."""
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    cur_dev = int(torch.cuda.current_device())
    seen = [int(group.rank()), int(group.size()), local, world // local, local_rank, cur_dev]
    outputs["topology"].copy_(torch.tensor(seen, dtype=torch.int32, device=device))
    print(
        f"t06-ring-nontma-002 rank {seen[0]}/{seen[1]}: "
        f"LOCAL_WORLD_SIZE={local} nodes={seen[3]} LOCAL_RANK={local_rank} device={cur_dev}",
        flush=True,
    )
    return world, local


def expand_rank_input(torch, x_band_rank, m, n, rank):
    """Expand a `[band_rows, N]` int8 tensor into `[M, N]` exact BF16 values.

    Each band of `band_rows` rows receives a deterministic rank-dependent shift
    `((band_idx * 3 + rank * 5) % 15) - 7` in `[-7, +7]`. With `x_band` values
    in `[-90, 90]`, every per-rank element lies in `[-97, +97]` and every 2-rank
    sum lies in `[-194, +194]`, exact bit-for-bit in BF16.
    """
    band_rows, band_cols = int(x_band_rank.shape[0]), int(x_band_rank.shape[1])
    if band_cols != n:
        raise ValueError(f"x_band width {band_cols} != N={n}")
    reps = (m + band_rows - 1) // band_rows
    row_ids = torch.arange(m, dtype=torch.int32, device=x_band_rank.device)
    band_ids = torch.div(row_ids, band_rows, rounding_mode="floor")
    shifts = ((band_ids * 3 + int(rank) * 5) % 15) - 7
    x_int = x_band_rank.to(torch.int32).repeat(reps, 1)[:m, :] + shifts[:, None]
    return x_int.to(torch.bfloat16).contiguous()


def run(rank, ranks, inputs, outputs, launch):
    """Per-rank gpurun entrypoint forcing K14 `ring_reduce_non_tma` on T06 repaired host."""
    geom = validate_launch(rank, ranks, launch)
    m = geom["M"]
    n = geom["N"]
    m_per_rank = geom["M_per_rank"]
    elems_per_rank = geom["elems_per_rank"]
    num_sms = geom["num_sms"]
    guard_elems = geom["guard_elems"]

    import torch

    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, TD_UTILS_SHA256, "triton_dist/utils.py")
    td_common_ops = importlib.import_module("triton_dist.kernels.nvidia.common_ops")
    verify_pinned_module(
        td_common_ops, TD_COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py"
    )
    td_rs = importlib.import_module("triton_dist.kernels.nvidia.reduce_scatter")
    verify_pinned_module(
        td_rs, TD_REDUCE_SCATTER_SHA256, "triton_dist/kernels/nvidia/reduce_scatter.py"
    )

    verify_pinned_file(T06_RS_FINAL_PATH, T06_RS_FINAL_SHA256, "T06 reduce_scatter_final.py")
    t06_mod = load_pinned_module(
        T06_FIXED_PATH,
        T06_FIXED_SHA256,
        "t06_ring_nontma_002_t06_fixed",
        "T06 repaired host 06-inter-node-reduce-scatter-fixed.py",
    )

    if getattr(t06_mod, "barrier_all_on_stream", None) is not td_common_ops.barrier_all_on_stream:
        raise RuntimeError(
            "T06 repaired host did not bind verified triton_dist.kernels.nvidia.common_ops.barrier_all_on_stream"
        )
    if getattr(t06_mod, "ring_reduce", None) is not td_rs.ring_reduce:
        raise RuntimeError(
            "T06 repaired host did not bind verified triton_dist.kernels.nvidia.reduce_scatter.ring_reduce"
        )
    if not callable(getattr(td_rs, "ring_reduce_non_tma", None)):
        raise RuntimeError("verified reduce_scatter module lacks ring_reduce_non_tma")

    x_band_all = inputs["x_band"]
    expected_band_shape = (ranks, geom["band_rows"], n)
    if tuple(x_band_all.shape) != expected_band_shape:
        raise ValueError(
            f"unexpected x_band shape {tuple(x_band_all.shape)} != {expected_band_shape}"
        )
    if tuple(outputs["output"].shape) != (m_per_rank, n):
        raise ValueError(
            f"unexpected output shape {tuple(outputs['output'].shape)} != {(m_per_rank, n)}"
        )
    if tuple(outputs["guard"].shape) != (guard_elems,):
        raise ValueError(
            f"unexpected guard shape {tuple(outputs['guard'].shape)} != {(guard_elems,)}"
        )

    group = td_utils.initialize_distributed()
    try:
        if (int(group.rank()), int(group.size())) != (rank, ranks):
            raise ValueError("T06 K14 runtime rank/world disagrees with launcher")

        device = x_band_all.device
        world, local = record_topology(torch, group, outputs, device)
        has_tma_fn = getattr(td_rs, "has_tma", None)
        has_tma_val = bool(has_tma_fn()) if callable(has_tma_fn) else None
        print(
            f"t06-ring-nontma-002 rank {rank}: case={geom['case']} M={m} N={n} "
            f"elems_per_rank={elems_per_rank} num_sms={num_sms} guard_elems={guard_elems} "
            f"has_tma()={has_tma_val} forcing direct ring_reduce_non_tma (K14)",
            flush=True,
        )

        x = expand_rank_input(torch, x_band_all[rank], m, n, rank)
        ctx = t06_mod.create_reduce_scater_2d_ctx(
            m,
            n,
            rank,
            world,
            local,
            torch.bfloat16,
            overlap_with_gemm=False,
            num_reduction_sms=num_sms,
        )
        try:
            stream = torch.cuda.current_stream()

            # Allocate one contiguous BF16 backing buffer holding the output
            # immediately followed by the guard region filled with GUARD_CANARY_BF16.
            backing = torch.empty(
                (elems_per_rank + guard_elems,),
                dtype=torch.bfloat16,
                device=device,
            )
            backing[:elems_per_rank].copy_(outputs["output"].reshape(-1))
            backing[elems_per_rank:].fill_(GUARD_CANARY_BF16)
            out_view = backing[:elems_per_rank].view(m_per_rank, n)
            guard_view = backing[elems_per_rank:]

            elem_bytes = int(backing.element_size())
            if (
                not out_view.is_contiguous()
                or not guard_view.is_contiguous()
                or out_view.data_ptr() != backing.data_ptr()
                or guard_view.data_ptr() != out_view.data_ptr() + elems_per_rank * elem_bytes
            ):
                raise RuntimeError(
                    "output and guard views must be contiguous and immediately adjacent in backing"
                )

            ctx.reduction_stream.wait_stream(stream)
            td_utils.nvshmem_barrier_all_on_stream(stream)

            scatter_bufs_intra_node, scatter_signal_buf_intra_node = (
                ctx.get_scatter_bufs_and_signal_for_each_node(x, 0)
            )
            t06_mod.intra_node_scatter(
                x,
                scatter_bufs_intra_node,
                scatter_signal_buf_intra_node,
                ctx.local_rank,
                stream,
                overlap_with_gemm=ctx.overlap_with_gemm,
            )
            td_common_ops.barrier_all_on_stream(ctx.barrier, stream)
            ctx.reduction_stream.wait_stream(stream)

            with torch.cuda.stream(ctx.reduction_stream):
                td_rs.ring_reduce_non_tma(
                    scatter_bufs_intra_node[ctx.local_rank],
                    out_view,
                    ctx.local_rank,
                    ctx.local_world_size,
                    num_sms=num_sms,
                )

            stream.wait_stream(ctx.reduction_stream)
            td_utils.nvshmem_barrier_all_on_stream(stream)
            ctx.reset_barriers()
            torch.cuda.synchronize()

            outputs["output"].copy_(out_view)
            outputs["guard"].copy_(guard_view)
            print(
                f"t06-ring-nontma-002 rank {rank}: ring_reduce_non_tma (K14) returned",
                flush=True,
            )
        finally:
            ctx.finalize()
            if hasattr(ctx, "barrier") and hasattr(ctx.barrier, "finalize"):
                ctx.barrier.finalize()
    finally:
        td_utils.finalize_distributed()
