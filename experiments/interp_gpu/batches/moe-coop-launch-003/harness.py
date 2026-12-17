"""Per-rank harnesses for batch `moe-coop-launch-003` (Ticket #1922; Refs #1698, #1909).

Records the actual runtime cooperative-launch selection for the repository's
repaired D2 and D6 MoE source files on pinned Triton-distributed `7908e4ea`.
This batch records launch selection only; it does not measure residency or the
ordering meaning of the grid barrier.

- `run_d2_v1`: loads `bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py`
  (Pattern A: `launch_cooperative_grid: tl.constexpr = False` + host
  `**launch_cooperative_grid_options()` at L696), running `all_to_all_v_offset_op`
  (`all_to_all_v_2d_kernel`) with `grid_size=2` (`num_pid != 1`, executing both
  L273 and the repaired L292 `barrier_on_this_grid` before the L293-L295
  `source_offset` write-back loop).
- `run_d6_copy_barrier`: loads `bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py`
  (Pattern B: `use_cooperative: tl.constexpr` + host `use_cooperative=True` at
  L345 and `**launch_cooperative_grid_options()` at L346), running
  `copy_and_reset_and_barrier_all_triton` (`_copy_and_reset_and_barrier_all_kernel`,
  grid `(16,)`, `barrier_on_this_grid` at L65 and L85).

Nothing of the pinned Triton-distributed checkout is edited. Each rank verifies
the SHA-256 of the repaired repository source file plus the installed pinned
`triton_dist/utils.py` and `triton_dist/kernels/nvidia/common_ops.py` before
launching, wraps only the loaded module's kernel object in-process to observe
the exact `grid`, launch `kwargs`, and compiled cooperative metadata without
altering arguments, prints `moe-coop-launch rank <r>: ...` lines, and writes
the 10-element `int32` `launch_mode` tensor:

    [0] rank
    [1] ranks (WORLD_SIZE)
    [2] triton_major (-1 if unparseable)
    [3] triton_minor (-1 if unparseable)
    [4] support_launch_cooperative_grid() (0 or 1)
    [5] launch_cooperative_grid_options().get("launch_cooperative_grid") is True (0 or 1)
    [6] observed kwarg launch_cooperative_grid (-1 absent, 0 False, 1 True)
    [7] observed kwarg use_cooperative (-1 absent, 0 False, 1 True)
    [8] observed grid[0] (-1 if non-tuple / unavailable)
    [9] compiled kernel metadata.launch_cooperative_grid (-1 unavailable, 0 False, 1 True)
"""
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[4]

D2_FIXED_PATH = ROOT / "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py"
D2_FIXED_SHA256 = "56ab86f4de8e5fe4c4617816705a572a67a6bd78ba3ea74ca95ac02702ebc6f1"

D6_FIXED_PATH = ROOT / "bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py"
D6_FIXED_SHA256 = "221cad86eed14aace295b8e360bee8a232aa524daa1f44875c973a54f120f935"

UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"
COMMON_OPS_SHA256 = "a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979"

_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)")


def verify_pinned_file(path, expected_sha256, label):
    """Verify a pinned repository source file matches its expected SHA-256."""
    path = Path(path)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"pinned {label} SHA-256 mismatch: expected {expected_sha256}, got {digest}"
        )
    return path


def load_pinned_module(path, expected_sha256, module_name, label):
    """Verify SHA-256 and load a pinned repository Python module by path."""
    verified = verify_pinned_file(path, expected_sha256, label)
    spec = importlib.util.spec_from_file_location(module_name, verified)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not create module spec for {label}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def verify_pinned_module(module, expected_sha256, label):
    """Verify the installed module source file matches Triton-distributed 7908e4ea."""
    path = Path(module.__file__)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"installed {label} differs from Triton-distributed 7908e4ea: "
            f"expected {expected_sha256}, got {digest}"
        )
    return digest


def parse_version_major_minor(version_str):
    match = _VERSION_RE.match(str(version_str))
    if not match:
        return -1, -1
    return int(match.group(1)), int(match.group(2))


def _tri_bool(mapping, key):
    if key not in mapping:
        return -1
    return 1 if bool(mapping[key]) else 0


def _compiled_coop_flag(ret):
    meta = getattr(ret, "metadata", None)
    val = getattr(meta, "launch_cooperative_grid", None)
    if isinstance(val, bool):
        return 1 if val else 0
    return -1


class _LaunchObserver:
    """Transparent kernel proxy that records grid, launch kwargs, and compiled metadata."""

    def __init__(self, kernel):
        self._kernel = kernel
        self.calls = []

    def __getitem__(self, grid):
        launcher = self._kernel[grid]

        def wrapped(*args, **kwargs):
            ret = launcher(*args, **kwargs)
            grid_x = -1
            if isinstance(grid, (tuple, list)) and grid and isinstance(grid[0], int):
                grid_x = int(grid[0])
            self.calls.append({
                "grid_x": grid_x,
                "kw_launch_cooperative_grid": _tri_bool(kwargs, "launch_cooperative_grid"),
                "kw_use_cooperative": _tri_bool(kwargs, "use_cooperative"),
                "compiled_coop": _compiled_coop_flag(ret),
            })
            return ret

        return wrapped

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def _validate_single_node_env(rank, ranks, label):
    if ranks != 2 or not (0 <= rank < ranks):
        raise ValueError(f"{label} requires ranks == 2 and 0 <= rank < 2 (got rank={rank}, ranks={ranks})")
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if local_world != ranks or local_rank != rank:
        raise ValueError(
            f"{label} expects single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK "
            f"(got local_rank={local_rank}, local_world={local_world}, rank={rank}, ranks={ranks})"
        )


def _say(rank, text):
    print(f"moe-coop-launch rank {rank}: {text}", flush=True)


def _build_launch_mode(rank, ranks, triton_version, support_coop, options_dict, call_record):
    major, minor = parse_version_major_minor(triton_version)
    options_has_coop = 1 if options_dict.get("launch_cooperative_grid") is True else 0
    return [
        int(rank),
        int(ranks),
        int(major),
        int(minor),
        1 if support_coop else 0,
        int(options_has_coop),
        int(call_record["kw_launch_cooperative_grid"]),
        int(call_record["kw_use_cooperative"]),
        int(call_record["grid_x"]),
        int(call_record["compiled_coop"]),
    ]


def _make_rank_rows(torch, rank, nrows, ncols, dtype, device):
    base = (rank + 1) * 16
    row_vals = torch.arange(base, base + nrows, dtype=torch.int32, device=device).to(dtype)
    return row_vals.unsqueeze(1).expand(nrows, ncols).contiguous()


def run_d2_v1(rank, ranks, inputs, outputs, launch):
    """Run repaired D2 V1 (`all_to_all_v_offset_op`) and record cooperative launch selection."""
    _validate_single_node_env(rank, ranks, "D2")
    if launch.get("row") != "D2":
        raise ValueError(f"unexpected D2 launch row marker: {launch.get('row')!r}")
    ne = int(launch["ne"])
    tokens_per_split = int(launch["tokens_per_split"])
    token_len = int(launch["token_len"])
    grid_size = int(launch["grid_size"])
    major_align = int(launch["major_align"])
    total_tokens = ranks * ne * tokens_per_split

    import torch
    import triton
    import triton_dist.utils as td_utils
    import triton_dist.kernels.nvidia.common_ops as common_ops

    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    verify_pinned_module(common_ops, COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")
    d2_mod = load_pinned_module(
        D2_FIXED_PATH,
        D2_FIXED_SHA256,
        "moe_coop_launch_003_d2_fixed",
        "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py",
    )

    triton_ver = str(triton.__version__)
    support_coop = bool(td_utils.support_launch_cooperative_grid())
    options_dict = dict(td_utils.launch_cooperative_grid_options())
    _say(
        rank,
        f"test=d2_v1/coop_launch triton={triton_ver} "
        f"support_launch_cooperative_grid={support_coop} "
        f"launch_cooperative_grid_options={options_dict}",
    )

    device = outputs["exchanged"].device
    td_utils.initialize_distributed()
    ctx = None
    orig_kernel = d2_mod.all_to_all_v_2d_kernel
    observer = _LaunchObserver(orig_kernel)
    try:
        ctx = d2_mod.create_context(
            rank=rank,
            world_size=ranks,
            ne=ne,
            k=tokens_per_split,
            token_len_elem=token_len,
            token_dtype=torch.bfloat16,
            overflow_factor=ranks,
            use_v2_kernel=False,
        )
        in_splits = torch.full((ranks, ne), tokens_per_split, dtype=torch.int32, device=device)
        inp = _make_rank_rows(torch, rank, total_tokens, token_len, torch.bfloat16, device)
        out_buf = torch.empty((total_tokens, token_len), dtype=torch.bfloat16, device=device)

        d2_mod.all_to_all_v_2d_kernel = observer
        try:
            d2_mod.all_to_all_v_offset_op(
                ctx,
                rank_in_row=True,
                input=inp,
                output=out_buf,
                in_splits=in_splits,
                copy_to_symm_buffer=True,
                return_tensor=True,
                major_align=major_align,
                grid_size=grid_size,
                has_input_offset=False,
                profiling=False,
            )
            torch.cuda.synchronize()
        finally:
            d2_mod.all_to_all_v_2d_kernel = orig_kernel

        if len(observer.calls) != 1:
            raise RuntimeError(f"expected 1 launch of all_to_all_v_2d_kernel, observed {len(observer.calls)}")
        values = _build_launch_mode(rank, ranks, triton_ver, support_coop, options_dict, observer.calls[0])
        _say(rank, f"test=d2_v1/coop_launch launch_mode={values}")
        outputs["exchanged"].copy_(out_buf)
        outputs["launch_mode"].copy_(torch.tensor(values, dtype=torch.int32, device=device))
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()


def run_d6_copy_barrier(rank, ranks, inputs, outputs, launch):
    """Run repaired D6 (`copy_and_reset_and_barrier_all_triton`) and record cooperative launch selection."""
    _validate_single_node_env(rank, ranks, "D6")
    if launch.get("row") != "D6":
        raise ValueError(f"unexpected D6 launch row marker: {launch.get('row')!r}")
    rows = int(launch["rows"])
    k_dim = int(launch["K"])

    import torch
    import triton
    import triton_dist.utils as td_utils
    import triton_dist.kernels.nvidia.common_ops as common_ops

    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    verify_pinned_module(common_ops, COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")
    d6_mod = load_pinned_module(
        D6_FIXED_PATH,
        D6_FIXED_SHA256,
        "moe_coop_launch_003_d6_fixed",
        "bench/dist/moe/allgather_group_gemm/allgather_group_gemm_fixed.py",
    )

    triton_ver = str(triton.__version__)
    support_coop = bool(td_utils.support_launch_cooperative_grid())
    options_dict = dict(td_utils.launch_cooperative_grid_options())
    _say(
        rank,
        f"test=d6_copy_barrier/coop_launch triton={triton_ver} "
        f"support_launch_cooperative_grid={support_coop} "
        f"launch_cooperative_grid_options={options_dict}",
    )

    device = outputs["copied"].device
    td_utils.initialize_distributed()
    ctx = None
    orig_kernel = d6_mod._copy_and_reset_and_barrier_all_kernel
    observer = _LaunchObserver(orig_kernel)
    try:
        ctx = d6_mod.MoEAllGatherGroupGEMMTensorParallelContext(
            max_ntokens=ranks * rows,
            N_per_rank=64,
            K=k_dim,
            num_experts=2,
            topk=1,
            dtype=torch.float16,
            rank=rank,
            num_ranks=ranks,
            num_local_ranks=ranks,
        )
        local_data = _make_rank_rows(torch, rank, rows, k_dim, torch.float16, device)

        d6_mod._copy_and_reset_and_barrier_all_kernel = observer
        try:
            ctx.copy_and_reset_and_barrier_all_triton(local_data)
            torch.cuda.synchronize()
        finally:
            d6_mod._copy_and_reset_and_barrier_all_kernel = orig_kernel

        if len(observer.calls) != 1:
            raise RuntimeError(
                f"expected 1 launch of _copy_and_reset_and_barrier_all_kernel, observed {len(observer.calls)}"
            )
        values = _build_launch_mode(rank, ranks, triton_ver, support_coop, options_dict, observer.calls[0])
        _say(rank, f"test=d6_copy_barrier/coop_launch launch_mode={values}")
        copied_slice = ctx.symm_workspace[rank * rows:(rank + 1) * rows, :]
        outputs["copied"].copy_(copied_slice)
        outputs["barrier"].copy_(ctx.symm_barrier)
        outputs["launch_mode"].copy_(torch.tensor(values, dtype=torch.int32, device=device))
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()
