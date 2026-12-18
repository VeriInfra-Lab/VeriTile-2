"""Per-rank harness for protocol-1 GPU batch `moe-a2a-003` (Issue #2076; Refs #2014).

Runs pinned original, trailing-barrier-only (`trailing_only`), and full host-only
repaired (`fixed`) D1 (`all_to_all_single_2d`) wrappers on one idle NVLink pair of
two H800 GPUs (`sm_90`, 2 ranks, Triton-distributed `7908e4ea`):

- `variant == "original"`: `bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py`
  (also verified against installed `triton_dist.kernels.nvidia.all_to_all_single_2d`)
- `variant == "trailing_only"`:
  `bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_trailing_only.py`
  (pinned original with only a trailing `nvshmem_barrier_all_on_stream()` added
  before `return output_tensor`; matching unified diff in
  `experiments/interp_gpu/batches/moe-a2a-003/all_to_all_single_2d_trailing_only.patch`)
- `variant == "fixed"`: `bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py`

Under `triton-dist` (`LOCAL_WORLD_SIZE == 2`), `original` and `trailing_only` take
`IS_INTRA_NODE=True` (skipping the mid `nvshmem_barrier_all_on_stream()` and running
K11 `barrier_all_intra_node_atomic_cas_block` in `cp_from_recv_buf`), with
`original` issuing 0 host barriers per round (`d1_path = [1, 1, 0, 0]`) and
`trailing_only` issuing 1 trailing host barrier per round (`d1_path = [1, 1, 1, 1]`).
Under `triton-dist-logical-nodes` (`logical_nodes == 2`, `LOCAL_WORLD_SIZE == 1`),
all three variants take `IS_INTRA_NODE=False`: `original` issues only the mid
barrier (`d1_path = [0, 0, 1, 1]`), while both `trailing_only` and `fixed` issue
both mid and trailing host barriers (`d1_path = [0, 0, 2, 2]`). Because
`create_all_to_all_single_2d_context` omits `local_world_size` (defaulting to 8),
the harness constructs `AllToAllSingle2DContext(..., local_world_size=LOCAL_WORLD_SIZE)`
directly.

Every vendored file and installed pinned `triton_dist` runtime module is verified
by exact SHA-256 before launch. Installed `triton_dist` submodules are loaded via
`importlib.import_module` and immediately verified with `verify_pinned_module`
before any attribute lookup so a same-named function exported on a parent package
cannot shadow the submodule object. Each kernel call is observed transparently
without altering arguments to record the 10-element `int32` `launch_mode` vector
matching `moe-coop-launch-002`:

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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

D1_ORIG_PATH = ROOT / "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d.py"
D1_ORIG_SHA256 = "a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6"

D1_TRAILING_ONLY_PATH = (
    ROOT / "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_trailing_only.py"
)
D1_TRAILING_ONLY_SHA256 = (
    "9ec8dc0a2152987e0ac23df8b66439e898ec40469bfb70171fce8af30e604dae"
)

D1_TRAILING_ONLY_PATCH_PATH = HERE / "all_to_all_single_2d_trailing_only.patch"
D1_TRAILING_ONLY_PATCH_SHA256 = (
    "1e23b4389b23a555776319f2d725e045c173857730a48f1933721e008e576723"
)

D1_FIXED_PATH = ROOT / "bench/dist/moe/all_to_all_single_2d/all_to_all_single_2d_fixed.py"
D1_FIXED_SHA256 = "6086aa3f8bc769e0df0fbced7c5c623a872ec28ae4215cfcc0ae97d3ed06e7b4"

UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"
COMMON_OPS_SHA256 = "a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979"

_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)")


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a vendored source or patch file before loading it."""
    path = Path(path)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {digest}"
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
    print(f"moe-a2a-003 rank {rank}: {text}", flush=True)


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
    """Run D1 (`original`, `trailing_only`, or `fixed`) across 2 context-reused rounds."""
    if ranks != 2 or not (0 <= rank < ranks):
        raise ValueError(f"D1 requires ranks == 2 and 0 <= rank < 2 (got rank={rank}, ranks={ranks})")
    if launch.get("row") != "D1":
        raise ValueError(f"unexpected D1 launch row marker: {launch.get('row')!r}")
    variant = launch.get("variant")
    if variant not in ("original", "trailing_only", "fixed"):
        raise ValueError(
            f"unsupported D1 variant {variant!r}; expected 'original', 'trailing_only', or 'fixed'"
        )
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

    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    common_ops = importlib.import_module("triton_dist.kernels.nvidia.common_ops")
    verify_pinned_module(common_ops, COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")
    if variant == "original":
        installed_d1 = importlib.import_module("triton_dist.kernels.nvidia.all_to_all_single_2d")
        verify_pinned_module(
            installed_d1, D1_ORIG_SHA256, "triton_dist/kernels/nvidia/all_to_all_single_2d.py"
        )
        mod = load_pinned_module(
            D1_ORIG_PATH, D1_ORIG_SHA256, "moe_a2a_003_d1_original", "D1 original"
        )
    elif variant == "trailing_only":
        verify_pinned_file(
            D1_TRAILING_ONLY_PATCH_PATH, D1_TRAILING_ONLY_PATCH_SHA256, "D1 trailing_only patch"
        )
        mod = load_pinned_module(
            D1_TRAILING_ONLY_PATH,
            D1_TRAILING_ONLY_SHA256,
            "moe_a2a_003_d1_trailing_only",
            "D1 trailing_only",
        )
    else:
        mod = load_pinned_module(
            D1_FIXED_PATH, D1_FIXED_SHA256, "moe_a2a_003_d1_fixed", "D1 fixed"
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


def run(rank, ranks, inputs, outputs, launch):
    """Unified per-rank entrypoint for `moe-a2a-003` (D1 only)."""
    row = launch.get("row")
    if row == "D1":
        return run_d1(rank, ranks, inputs, outputs, launch)
    raise ValueError(f"unsupported row {row!r}; expected 'D1'")
