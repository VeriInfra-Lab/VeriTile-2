"""Per-rank harnesses for protocol-1 GPU batch `moe-a2a-002` (Issue #1976; supersedes `moe-a2a-001` from #1942).

Runs pinned original and repaired MoE all-to-all kernels on one NVLink pair
(`sm_90`, 2 ranks, Triton-distributed `7908e4ea`):

- **D1 (`row == "D1"`):**
  - `variant == "original"`: `bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py`
  - `variant == "fixed"`: `bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py`
  Under `triton-dist` (`LOCAL_WORLD_SIZE == 2`), `original` takes `IS_INTRA_NODE=True`
  (skipping `nvshmem_barrier_all_on_stream()` and running K11
  `barrier_all_intra_node_atomic_cas_block` in `cp_from_recv_buf`, with no trailing
  barrier) while `fixed` unconditionally runs `IS_INTRA_NODE=False` with both mid
  and trailing `nvshmem_barrier_all_on_stream()`. Under `triton-dist-logical-nodes`
  (`logical_nodes == 2`, `LOCAL_WORLD_SIZE == 1`), both `original` and `fixed` take
  `IS_INTRA_NODE=False` (`original` issues only the mid barrier; `fixed` issues both
  mid and trailing barriers). Because `create_all_to_all_single_2d_context` omits
  `local_world_size` (defaulting to 8), the harness constructs
  `AllToAllSingle2DContext(..., local_world_size=LOCAL_WORLD_SIZE)` directly.
- **D2 (`row == "D2"`):**
  - `variant == "original"`: `bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py`
  - `variant == "aligned"`: `bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_aligned.py`
  Runs `all_to_all_vdev_2d` (`rank_in_row=True, has_input_offset=False`, `grid_size=2`)
  on flat (`MAJOR_ALIGN=1`, normal) and aligned (`MAJOR_ALIGN=4`, `ne=3`, boundary)
  configurations across 2 consecutive rounds reusing one `AllToAllContext`.

Every vendored file and installed pinned `triton_dist` runtime module is verified
by exact SHA-256 before launch. Installed `triton_dist` submodules are loaded via
`importlib.import_module` so that a same-named function attribute exported on a
parent package (such as `triton_dist.kernels.nvidia.all_to_all_single_2d`) cannot
shadow the submodule object. Each kernel call is observed transparently without
altering arguments to record the 10-element `int32` `launch_mode` vector matching
`moe-coop-launch-002`:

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
import importlib
import importlib.util
import os
from pathlib import Path
import re
import sys
import types

ROOT = Path(__file__).resolve().parents[4]

D1_ORIG_PATH = ROOT / "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py"
D1_ORIG_SHA256 = "a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6"

D1_FIXED_PATH = ROOT / "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py"
D1_FIXED_SHA256 = "6086aa3f8bc769e0df0fbced7c5c623a872ec28ae4215cfcc0ae97d3ed06e7b4"

D2_ORIG_PATH = ROOT / "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset.py"
D2_ORIG_SHA256 = "9dd3118ad52069791b1ba7915660fc1cc378fa21f787ab70f6ed10affe0a02d8"

D2_ALIGNED_PATH = ROOT / "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_aligned.py"
D2_ALIGNED_SHA256 = "0a9e69837bd27a18a77c9aaa345815cdb705e1cf888df793e9d3c655451314c2"

UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"
COMMON_OPS_SHA256 = "a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979"

_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)")


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a vendored source file before loading or launching it."""
    path = Path(path)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {digest}"
        )
    return path


def import_installed_module(module_name):
    """Import an installed submodule by dotted name without parent-package attribute shadowing."""
    module = importlib.import_module(module_name)
    if not isinstance(module, types.ModuleType):
        raise TypeError(
            f"installed {module_name} is not a module (got {type(module).__name__})"
        )
    if not getattr(module, "__file__", None):
        raise ValueError(f"installed {module_name} has no __file__ attribute")
    return module


def verify_pinned_module(module, expected_sha256, label):
    """Verify the installed runtime module matches Triton-distributed 7908e4ea."""
    if not isinstance(module, types.ModuleType):
        raise TypeError(
            f"installed {label} is not a module (got {type(module).__name__})"
        )
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        raise ValueError(f"installed {label} has no __file__ attribute")
    path = Path(mod_file)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"installed {label} differs from Triton-distributed 7908e4ea: "
            f"expected {expected_sha256}, got {digest}"
        )
    return digest


def load_pinned_module(path, expected_sha256, module_name, label):
    """Verify SHA-256 and import a vendored source module."""
    verified = verify_pinned_file(path, expected_sha256, label)
    spec = importlib.util.spec_from_file_location(module_name, verified)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not create module spec for {label}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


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
    """Transparent kernel proxy recording grid, launch kwargs, and compiled metadata."""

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
                "kw_is_intra_node": _tri_bool(kwargs, "IS_INTRA_NODE"),
                "compiled_coop": _compiled_coop_flag(ret),
            })
            return ret

        return wrapped

    def __getattr__(self, name):
        return getattr(self._kernel, name)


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


def _say(rank, text):
    print(f"moe-a2a-002 rank {rank}: {text}", flush=True)


def _record_topology(torch, group, outputs, device):
    """Record `[rank, world_size, local_world_size, nnodes, local_rank, device]`."""
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    cur_dev = int(torch.cuda.current_device())
    seen = [int(group.rank()), int(group.size()), local, world // local, local_rank, cur_dev]
    outputs["topology"].copy_(torch.tensor(seen, dtype=torch.int32, device=device))
    _say(
        seen[0],
        f"topology rank={seen[0]}/{seen[1]} LOCAL_WORLD_SIZE={local} "
        f"nodes={seen[3]} LOCAL_RANK={local_rank} device={cur_dev}",
    )
    return world, local


def _validate_d2_single_node_env(rank, ranks):
    if ranks != 2 or not (0 <= rank < ranks):
        raise ValueError(f"D2 requires ranks == 2 and 0 <= rank < 2 (got rank={rank}, ranks={ranks})")
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if local_world != ranks or local_rank != rank:
        raise ValueError(
            "D2 expects single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE and LOCAL_RANK==RANK "
            f"(got local_rank={local_rank}, local_world={local_world}, rank={rank}, ranks={ranks})"
        )


def _consistent_launch_mode(rank, ranks, triton_ver, support_coop, options_dict, calls, label):
    if len(calls) != 2:
        raise RuntimeError(f"expected 2 launches of {label}, observed {len(calls)}")
    modes = [
        _build_launch_mode(rank, ranks, triton_ver, support_coop, options_dict, rec)
        for rec in calls
    ]
    if modes[0] != modes[1]:
        raise RuntimeError(f"{label} launch_mode drifted across rounds: {modes[0]} != {modes[1]}")
    return modes[0]


def run_d1(rank, ranks, inputs, outputs, launch):
    """Run D1 (`all_to_all_single_2d` original or fixed) across 2 context-reused rounds."""
    if ranks != 2 or not (0 <= rank < ranks):
        raise ValueError(f"D1 requires ranks == 2 and 0 <= rank < 2 (got rank={rank}, ranks={ranks})")
    if launch.get("row") != "D1":
        raise ValueError(f"unexpected D1 launch row marker: {launch.get('row')!r}")
    variant = launch.get("variant")
    if variant not in ("original", "fixed"):
        raise ValueError(f"unsupported D1 variant {variant!r}; expected 'original' or 'fixed'")
    rounds = int(launch["rounds"])
    if rounds != 2:
        raise ValueError(f"D1 expects rounds == 2, got {rounds}")

    hidden_dim = int(launch["hidden_dim"])
    max_m = int(launch["max_m"])
    num_sm = int(launch["num_sm"])
    max_out_rows = int(launch["max_out_rows"])
    splits_r0 = launch["splits_r0"]
    splits_r1 = launch["splits_r1"]
    for label, mat in (("splits_r0", splits_r0), ("splits_r1", splits_r1)):
        if len(mat) != ranks or any(len(row) != ranks for row in mat):
            raise ValueError(f"{label} must be a {ranks}x{ranks} matrix")

    import torch
    import triton

    td_utils = import_installed_module("triton_dist.utils")
    common_ops = import_installed_module("triton_dist.kernels.nvidia.common_ops")

    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    verify_pinned_module(common_ops, COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")
    if variant == "original":
        installed_d1 = import_installed_module("triton_dist.kernels.nvidia.all_to_all_single_2d")
        verify_pinned_module(
            installed_d1, D1_ORIG_SHA256, "triton_dist/kernels/nvidia/all_to_all_single_2d.py"
        )
        mod = load_pinned_module(
            D1_ORIG_PATH, D1_ORIG_SHA256, "moe_a2a_002_d1_original", "D1 original"
        )
    else:
        mod = load_pinned_module(
            D1_FIXED_PATH, D1_FIXED_SHA256, "moe_a2a_002_d1_fixed", "D1 fixed"
        )

    triton_ver = str(triton.__version__)
    support_coop = bool(td_utils.support_launch_cooperative_grid())
    options_dict = dict(td_utils.launch_cooperative_grid_options())
    _say(
        rank,
        f"D1 variant={variant} triton={triton_ver} "
        f"support_launch_cooperative_grid={support_coop} "
        f"launch_cooperative_grid_options={options_dict}",
    )

    device = outputs["out_r0"].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if (int(group.rank()), int(group.size())) != (rank, ranks):
            raise RuntimeError(
                f"group rank/size {(group.rank(), group.size())} != {(rank, ranks)}"
            )
        _, local_world_size = _record_topology(torch, group, outputs, device)

        # `create_all_to_all_single_2d_context` omits `local_world_size` (defaulting to 8);
        # pass the launcher's `LOCAL_WORLD_SIZE` explicitly so logical-node runs see
        # `world_size > local_world_size`.
        ctx = mod.AllToAllSingle2DContext(
            max_m=max_m,
            hidden_dim=hidden_dim,
            rank=rank,
            world_size=ranks,
            dtype=torch.bfloat16,
            local_world_size=local_world_size,
        )

        inp_r0 = inputs["tokens_r0"][rank].to(torch.bfloat16).contiguous()
        inp_r1 = inputs["tokens_r1"][rank].to(torch.bfloat16).contiguous()

        in_splits_r0_list = [int(v) for v in splits_r0[rank]]
        out_splits_r0_list = [int(splits_r0[src][rank]) for src in range(ranks)]
        in_splits_r1_list = [int(v) for v in splits_r1[rank]]
        out_splits_r1_list = [int(splits_r1[src][rank]) for src in range(ranks)]

        recv_rows_r0 = sum(out_splits_r0_list)
        recv_rows_r1 = sum(out_splits_r1_list)
        if recv_rows_r0 > max_out_rows or recv_rows_r1 > max_out_rows:
            raise ValueError(
                f"recv rows ({recv_rows_r0}, {recv_rows_r1}) exceed max_out_rows={max_out_rows}"
            )

        in_splits_r0 = torch.tensor(in_splits_r0_list, dtype=torch.int32, device=device)
        out_splits_r0 = torch.tensor(out_splits_r0_list, dtype=torch.int32, device=device)
        in_splits_r1 = torch.tensor(in_splits_r1_list, dtype=torch.int32, device=device)
        out_splits_r1 = torch.tensor(out_splits_r1_list, dtype=torch.int32, device=device)

        out_r0_buf = torch.zeros((max_out_rows, hidden_dim), dtype=torch.bfloat16, device=device)
        out_r1_buf = torch.zeros((max_out_rows, hidden_dim), dtype=torch.bfloat16, device=device)

        orig_send = mod.all_to_all_single_2d_kernel
        orig_copy = mod.cp_from_recv_buf
        orig_barrier = mod.nvshmem_barrier_all_on_stream
        send_obs = _LaunchObserver(orig_send)
        copy_obs = _LaunchObserver(orig_copy)
        barrier_counts = [0]

        def counted_barrier(*args, **kwargs):
            barrier_counts[0] += 1
            return orig_barrier(*args, **kwargs)

        mod.all_to_all_single_2d_kernel = send_obs
        mod.cp_from_recv_buf = copy_obs
        mod.nvshmem_barrier_all_on_stream = counted_barrier
        try:
            # Two consecutive rounds reusing one AllToAllSingle2DContext without any
            # harness-inserted barrier or synchronization between rounds.
            mod.all_to_all_single_2d(
                ctx, inp_r0, out_r0_buf[:recv_rows_r0], in_splits_r0, out_splits_r0, num_sm
            )
            barriers_r0 = barrier_counts[0]
            mod.all_to_all_single_2d(
                ctx, inp_r1, out_r1_buf[:recv_rows_r1], in_splits_r1, out_splits_r1, num_sm
            )
            barriers_r1 = barrier_counts[0] - barriers_r0
            torch.cuda.synchronize()
        finally:
            mod.all_to_all_single_2d_kernel = orig_send
            mod.cp_from_recv_buf = orig_copy
            mod.nvshmem_barrier_all_on_stream = orig_barrier

        send_mode = _consistent_launch_mode(
            rank, ranks, triton_ver, support_coop, options_dict,
            send_obs.calls, "all_to_all_single_2d_kernel",
        )
        copy_mode = _consistent_launch_mode(
            rank, ranks, triton_ver, support_coop, options_dict,
            copy_obs.calls, "cp_from_recv_buf",
        )
        d1_path = [
            int(copy_obs.calls[0]["kw_is_intra_node"]),
            int(copy_obs.calls[1]["kw_is_intra_node"]),
            int(barriers_r0),
            int(barriers_r1),
        ]
        _say(
            rank,
            f"D1 variant={variant} launch_mode={send_mode} "
            f"copy_launch_mode={copy_mode} d1_path={d1_path}",
        )
        outputs["launch_mode"].copy_(torch.tensor(send_mode, dtype=torch.int32, device=device))
        outputs["copy_launch_mode"].copy_(torch.tensor(copy_mode, dtype=torch.int32, device=device))
        outputs["d1_path"].copy_(torch.tensor(d1_path, dtype=torch.int32, device=device))
        outputs["out_r0"].copy_(out_r0_buf)
        outputs["out_r1"].copy_(out_r1_buf)
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()


def _scalar_int(val):
    return int(val.item()) if hasattr(val, "item") else int(val)


def run_d2(rank, ranks, inputs, outputs, launch):
    """Run D2 (`all_to_all_vdev_2d` original or aligned) across 2 context-reused rounds."""
    _validate_d2_single_node_env(rank, ranks)
    if launch.get("row") != "D2":
        raise ValueError(f"unexpected D2 launch row marker: {launch.get('row')!r}")
    variant = launch.get("variant")
    if variant not in ("original", "aligned"):
        raise ValueError(f"unsupported D2 variant {variant!r}; expected 'original' or 'aligned'")
    rounds = int(launch["rounds"])
    if rounds != 2:
        raise ValueError(f"D2 expects rounds == 2, got {rounds}")

    ne = int(launch["ne"])
    k_param = int(launch["k"])
    token_len = int(launch["token_len"])
    major_align = int(launch["major_align"])
    grid_size = int(launch["grid_size"])
    overflow_factor = int(launch["overflow_factor"])
    max_out_tokens = int(launch["max_out_tokens"])
    splits_r0 = launch["splits_r0"]
    splits_r1 = launch["splits_r1"]
    for label, cube in (("splits_r0", splits_r0), ("splits_r1", splits_r1)):
        if (len(cube) != ranks
                or any(len(mat) != ranks or any(len(row) != ne for row in mat) for mat in cube)):
            raise ValueError(f"{label} must have shape ({ranks}, {ranks}, {ne})")

    import torch
    import triton

    td_utils = import_installed_module("triton_dist.utils")
    common_ops = import_installed_module("triton_dist.kernels.nvidia.common_ops")

    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    verify_pinned_module(common_ops, COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")
    if variant == "original":
        installed_d2 = import_installed_module(
            "triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset"
        )
        verify_pinned_module(
            installed_d2, D2_ORIG_SHA256, "triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py"
        )
        mod = load_pinned_module(
            D2_ORIG_PATH, D2_ORIG_SHA256, "moe_a2a_002_d2_original", "D2 original"
        )
    else:
        mod = load_pinned_module(
            D2_ALIGNED_PATH, D2_ALIGNED_SHA256, "moe_a2a_002_d2_aligned", "D2 aligned"
        )

    triton_ver = str(triton.__version__)
    support_coop = bool(td_utils.support_launch_cooperative_grid())
    options_dict = dict(td_utils.launch_cooperative_grid_options())
    _say(
        rank,
        f"D2 variant={variant} ne={ne} major_align={major_align} grid_size={grid_size} "
        f"triton={triton_ver} support_launch_cooperative_grid={support_coop} "
        f"launch_cooperative_grid_options={options_dict}",
    )

    device = outputs["out_r0"].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if (int(group.rank()), int(group.size())) != (rank, ranks):
            raise RuntimeError(
                f"group rank/size {(group.rank(), group.size())} != {(rank, ranks)}"
            )
        _record_topology(torch, group, outputs, device)

        ctx = mod.create_context(
            rank=rank,
            world_size=ranks,
            ne=ne,
            k=k_param,
            token_len_elem=token_len,
            token_dtype=torch.bfloat16,
            overflow_factor=overflow_factor,
            use_v2_kernel=False,
        )
        # Zero the symmetric payload buffer once before round 0 so alignment padding
        # rows start at deterministic 0.0 rather than uninitialized heap bytes.
        # No clear or cross-rank barrier is inserted between round 0 and round 1.
        ctx.data_meta_buf.zero_()
        td_utils.nvshmem_barrier_all_on_stream(torch.cuda.current_stream())

        inp_r0 = inputs["tokens_r0"][rank].to(torch.bfloat16).contiguous()
        inp_r1 = inputs["tokens_r1"][rank].to(torch.bfloat16).contiguous()
        in_splits_r0 = torch.tensor(splits_r0[rank], dtype=torch.int32, device=device)
        in_splits_r1 = torch.tensor(splits_r1[rank], dtype=torch.int32, device=device)

        out_r0_buf = torch.zeros((max_out_tokens, token_len), dtype=torch.bfloat16, device=device)
        out_r1_buf = torch.zeros((max_out_tokens, token_len), dtype=torch.bfloat16, device=device)
        nsplits = ranks * ne
        offsets_r0_buf = torch.empty((nsplits,), dtype=torch.int32, device=device)
        offsets_r1_buf = torch.empty((nsplits,), dtype=torch.int32, device=device)

        orig_kernel = mod.all_to_all_v_2d_kernel
        observer = _LaunchObserver(orig_kernel)
        mod.all_to_all_v_2d_kernel = observer
        try:
            _, ntok_r0 = mod.all_to_all_vdev_2d(
                ctx,
                input=inp_r0,
                output=out_r0_buf,
                in_splits=in_splits_r0,
                copy_to_symm_buffer=True,
                major_align=major_align,
                grid_size=grid_size,
                profiling=False,
            )
            offsets_r0_buf.copy_(ctx.local_offset_buf)
            _, ntok_r1 = mod.all_to_all_vdev_2d(
                ctx,
                input=inp_r1,
                output=out_r1_buf,
                in_splits=in_splits_r1,
                copy_to_symm_buffer=True,
                major_align=major_align,
                grid_size=grid_size,
                profiling=False,
            )
            offsets_r1_buf.copy_(ctx.local_offset_buf)
            torch.cuda.synchronize()
        finally:
            mod.all_to_all_v_2d_kernel = orig_kernel

        launch_mode = _consistent_launch_mode(
            rank, ranks, triton_ver, support_coop, options_dict,
            observer.calls, "all_to_all_v_2d_kernel",
        )
        d2_meta = [
            int(ctx.partial_sum_buf.numel()),
            _scalar_int(ntok_r0),
            _scalar_int(ntok_r1),
            len(observer.calls),
        ]
        _say(rank, f"D2 variant={variant} launch_mode={launch_mode} d2_meta={d2_meta}")
        outputs["launch_mode"].copy_(torch.tensor(launch_mode, dtype=torch.int32, device=device))
        outputs["d2_meta"].copy_(torch.tensor(d2_meta, dtype=torch.int32, device=device))
        outputs["offsets_r0"].copy_(offsets_r0_buf)
        outputs["offsets_r1"].copy_(offsets_r1_buf)
        outputs["out_r0"].copy_(out_r0_buf)
        outputs["out_r1"].copy_(out_r1_buf)
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()


def run(rank, ranks, inputs, outputs, launch):
    """Unified per-rank entrypoint dispatching on `launch['row']` (`D1` or `D2`)."""
    row = launch.get("row")
    if row == "D1":
        return run_d1(rank, ranks, inputs, outputs, launch)
    if row == "D2":
        return run_d2(rank, ranks, inputs, outputs, launch)
    raise ValueError(f"unsupported row {row!r}; expected 'D1' or 'D2'")
