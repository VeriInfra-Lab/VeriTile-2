"""Per-rank harness for protocol-1 GPU batch `moe-a2a-004` (Issue #2498; owner list 63 item 7).

Runs the repository's repaired D2 dispatch kernel
(`bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py`)
on one NVLink pair (`sm_90`, 2 ranks, Triton-distributed `7908e4ea`, no timing;
may run on a partially occupied NVLink pair per owner list 63 item 5):

- `d2/fixed/normal`: `ne=2`, `MAJOR_ALIGN=1`, `grid_size=2`, `token_len=64`,
  `rounds=2` (exact `moe-a2a-002` D2 normal geometry, 10 repeats).
- `d2/fixed/boundary`: `ne=3`, `MAJOR_ALIGN=1`, `grid_size=2`, `token_len=64`,
  `rounds=2` (exact `moe-a2a-002` D2 boundary splits with empty expert rows,
  zero-length splits, and trailing zero split, held within `_fixed.py`'s signed
  `MAJOR_ALIGN <= 1` flat-scan scope, 10 repeats).

Every vendored file and installed pinned `triton_dist` runtime module is verified
by exact SHA-256 before any attribute access or launch. Installed `triton_dist`
submodules are loaded via `importlib.import_module` and immediately verified with
`verify_pinned_module` so a same-named function exported on a parent package
cannot shadow the submodule object. Each kernel launch is observed transparently
without altering arguments to record the 10-element `int32` `launch_mode` vector
matching `moe-coop-launch-002` / `moe-coop-launch-003`:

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

D2_FIXED_PATH = ROOT / "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py"
D2_FIXED_SHA256 = "56ab86f4de8e5fe4c4617816705a572a67a6bd78ba3ea74ca95ac02702ebc6f1"

UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"
COMMON_OPS_SHA256 = "a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979"

_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)")


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a vendored repository source file before loading it."""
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
    """Verify SHA-256 and import a vendored repository source module."""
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
    print(f"moe-a2a-004 rank {rank}: {text}", flush=True)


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
        raise ValueError(
            f"D2 requires ranks == 2 and 0 <= rank < 2 (got rank={rank}, ranks={ranks})"
        )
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


def _scalar_int(val):
    return int(val.item()) if hasattr(val, "item") else int(val)


def run(rank, ranks, inputs, outputs, launch):
    """Run repaired D2 dispatch (`all_to_all_vdev_2d_offset_fixed.py`) across 2 context-reused rounds."""
    _validate_d2_single_node_env(rank, ranks)
    if launch.get("row") != "D2":
        raise ValueError(f"unexpected D2 launch row marker: {launch.get('row')!r}")
    variant = launch.get("variant")
    if variant != "fixed":
        raise ValueError(f"unsupported D2 variant {variant!r}; expected 'fixed'")
    rounds = int(launch["rounds"])
    if rounds != 2:
        raise ValueError(f"D2 expects rounds == 2, got {rounds}")

    ne = int(launch["ne"])
    k_param = int(launch["k"])
    token_len = int(launch["token_len"])
    major_align = int(launch["major_align"])
    if major_align > 1:
        raise ValueError(
            f"D2 _fixed.py signed scope requires major_align <= 1, got {major_align}"
        )
    grid_size = int(launch["grid_size"])
    overflow_factor = int(launch["overflow_factor"])
    max_out_tokens = int(launch["max_out_tokens"])
    splits_r0 = launch["splits_r0"]
    splits_r1 = launch["splits_r1"]
    for label, cube in (("splits_r0", splits_r0), ("splits_r1", splits_r1)):
        if (
            len(cube) != ranks
            or any(len(mat) != ranks or any(len(row) != ne for row in mat) for mat in cube)
        ):
            raise ValueError(f"{label} must have shape ({ranks}, {ranks}, {ne})")

    import torch
    import triton

    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    common_ops = importlib.import_module("triton_dist.kernels.nvidia.common_ops")
    verify_pinned_module(common_ops, COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")
    mod = load_pinned_module(
        D2_FIXED_PATH,
        D2_FIXED_SHA256,
        "moe_a2a_004_d2_fixed",
        "bench/dist/moe/all_to_all_vdev_2d_offset/all_to_all_vdev_2d_offset_fixed.py",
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
        # Zero the symmetric payload buffer once before round 0 so unused rows
        # start at deterministic 0.0 rather than uninitialized heap bytes.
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
        source_offset_r0_buf = torch.empty((nsplits,), dtype=torch.int32, device=device)
        source_offset_r1_buf = torch.empty((nsplits,), dtype=torch.int32, device=device)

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
            source_offset_r0_buf.copy_(ctx.combine_splits_offsets[nsplits:2 * nsplits])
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
            source_offset_r1_buf.copy_(ctx.combine_splits_offsets[nsplits:2 * nsplits])
            torch.cuda.synchronize()
        finally:
            mod.all_to_all_v_2d_kernel = orig_kernel

        launch_mode = _consistent_launch_mode(
            rank,
            ranks,
            triton_ver,
            support_coop,
            options_dict,
            observer.calls,
            "all_to_all_v_2d_kernel",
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
        outputs["source_offset_r0"].copy_(source_offset_r0_buf)
        outputs["source_offset_r1"].copy_(source_offset_r1_buf)
        outputs["out_r0"].copy_(out_r0_buf)
        outputs["out_r1"].copy_(out_r1_buf)
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()
