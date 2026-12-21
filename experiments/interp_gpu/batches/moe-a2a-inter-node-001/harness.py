"""Per-rank harness for protocol-1 GPU batch `moe-a2a-inter-node-001` (Issue #2497).

Runs pinned original and repaired D3 (`all_to_all_vdev_2d_offset_inter_node`)
kernels on one H800 NVLink pair (`sm_90`, 2 ranks as 2 logical nodes of 1 rank
each via `triton-dist-logical-nodes`, `LOCAL_WORLD_SIZE=1`, `nnodes=2`,
Triton-distributed `7908e4ea`):

- `variant == "original"`:
  `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py`
  (unmodified vendored copy of `7908e4ea`, with its 3-line attribution header;
  both full file digest and stripped upstream body digest are verified, and the
  installed `triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset_inter_node`
  module is verified against the upstream body digest).
- `variant == "fixed"`:
  `bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node_fixed.py`
  (repaired protocol: C1-C16, H1-H2 relay forwarding, SHMEM signal zeroing and
  waits, pre-signal and pre-barrier `quiet()`, K11 CAS barrier deleted).

Every test runs `all_to_all_vdev_2d` (`rank_in_row=True`, `has_input_offset=False`,
`major_align=1`) across 2 consecutive rounds reusing a single `AllToAllContext`
(exercising C8 signal-pad reuse and pinned `send_recv_num_tokens` ring stages)
with no harness-inserted cross-rank barrier between round 0 and round 1.

Every vendored file and every imported installed `triton_dist` runtime module is
loaded via `importlib.import_module` and verified by exact SHA-256 through
`verify_pinned_module` before any use. Each kernel call is observed
transparently without altering arguments to record the 10-element `int32`
`launch_mode` vector matching `moe-coop-launch-002` and `moe-a2a-002`:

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

# Pinned vendored D3 sources (read-only).
D3_ORIG_PATH = (
    ROOT / "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node.py"
)
D3_ORIG_SHA256 = "3935f9471df2d6364b7b985be41ddbe24e9768bbde6650be77700dacf43594d5"
D3_UPSTREAM_BODY_SHA256 = "d66f08375db9bc2fcf109c118c9820fb68d0279a91cfb907616ca0c6b2ff7d4b"

D3_FIXED_PATH = (
    ROOT / "bench/dist/moe/all_to_all_vdev_2d_offset_inter_node/all_to_all_vdev_2d_offset_inter_node_fixed.py"
)
D3_FIXED_SHA256 = "87d8a638884095be2e201e72a4017e9883a98fe4e42219c5a7c804991d05d766"

# Pinned installed Triton-distributed 7908e4ea runtime modules.
UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"
COMMON_OPS_SHA256 = "a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979"
D2_ORIG_SHA256 = "9dd3118ad52069791b1ba7915660fc1cc378fa21f787ab70f6ed10affe0a02d8"

_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)")


def verify_pinned_file(path, expected_sha256, label):
    """Verify the exact SHA-256 of a vendored source file before loading it."""
    path = Path(path)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {digest}"
        )
    return path


def verify_stripped_body(path, expected_sha256, label):
    """Verify the SHA-256 of a vendored source file after its 3-line attribution header."""
    raw = Path(path).read_bytes()
    parts = raw.split(b"\n", 3)
    if len(parts) < 4:
        raise ValueError(f"{label} missing 3-line attribution header")
    digest = sha256(parts[3]).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"{label} upstream body SHA-256 mismatch: expected {expected_sha256}, got {digest}"
        )
    return digest


def import_installed_module(module_name):
    """Import an installed submodule by dotted name without parent-package shadowing."""
    module = importlib.import_module(module_name)
    if not isinstance(module, types.ModuleType):
        raise TypeError(
            f"installed {module_name} is not a module (got {type(module).__name__})"
        )
    if not getattr(module, "__file__", None):
        raise ValueError(f"installed {module_name} has no __file__ attribute")
    return module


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


def load_pinned_module(path, expected_sha256, module_name, label, *, upstream_body_sha256=None):
    """Verify SHA-256 (and optional stripped upstream body) and import a vendored source module."""
    verified = verify_pinned_file(path, expected_sha256, label)
    if upstream_body_sha256 is not None:
        verify_stripped_body(verified, upstream_body_sha256, label)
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


def _say(rank, text):
    print(f"moe-a2a-inter-node-001 rank {rank}: {text}", flush=True)


def _scalar_int(val):
    return int(val.item()) if hasattr(val, "item") else int(val)


def _validate_logical_nodes_env(rank, ranks):
    """Require 2 ranks arranged as 2 logical nodes of 1 local rank each."""
    if ranks != 2 or not (0 <= rank < ranks):
        raise ValueError(
            f"D3 logical-nodes batch requires ranks == 2 and 0 <= rank < 2 "
            f"(got rank={rank}, ranks={ranks})"
        )
    world = int(os.environ["WORLD_SIZE"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != ranks or local_world != 1 or local_rank != 0:
        raise ValueError(
            "D3 logical-nodes batch requires WORLD_SIZE==2, LOCAL_WORLD_SIZE==1, LOCAL_RANK==0 "
            f"(got world={world}, local_world={local_world}, local_rank={local_rank})"
        )
    return world, local_world, local_rank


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


def run(rank, ranks, inputs, outputs, launch):
    """Run D3 (`all_to_all_vdev_2d` original or fixed) on 2 logical nodes across 2 rounds."""
    _, local_world_size, _ = _validate_logical_nodes_env(rank, ranks)
    if launch.get("row") != "D3":
        raise ValueError(f"unexpected D3 launch row marker: {launch.get('row')!r}")
    variant = launch.get("variant")
    if variant not in ("original", "fixed"):
        raise ValueError(f"unsupported D3 variant {variant!r}; expected 'original' or 'fixed'")
    rounds = int(launch["rounds"])
    if rounds != 2:
        raise ValueError(f"D3 batch expects rounds == 2, got {rounds}")

    ne = int(launch["ne"])
    k_param = int(launch["k"])
    token_len = int(launch["token_len"])
    major_align = int(launch["major_align"])
    grid_size = int(launch["grid_size"])
    overflow_factor = int(launch["overflow_factor"])
    max_token_num_per_rank = int(launch["max_token_num_per_rank"])
    max_out_tokens = int(launch["max_out_tokens"])
    if major_align != 1:
        raise ValueError(f"D3 batch expects major_align == 1, got {major_align}")
    if grid_size < 2:
        raise ValueError(f"D3 requires grid_size >= 2 so pid >= 1 pushes data (got {grid_size})")

    splits_r0 = launch["splits_r0"]
    splits_r1 = launch["splits_r1"]
    for label, cube in (("splits_r0", splits_r0), ("splits_r1", splits_r1)):
        if (
            len(cube) != ranks
            or any(len(mat) != ranks or any(len(row) != ne for row in mat) for mat in cube)
        ):
            raise ValueError(f"{label} must have shape ({ranks}, {ranks}, {ne})")
        for s in range(ranks):
            for d in range(ranks):
                for e in range(ne):
                    if int(cube[s][d][e]) < 0:
                        raise ValueError(f"{label}[{s}][{d}][{e}] must be non-negative")

    import torch
    import triton

    td_utils = import_installed_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")

    common_ops = import_installed_module("triton_dist.kernels.nvidia.common_ops")
    verify_pinned_module(common_ops, COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")

    d2_scan_mod = import_installed_module("triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset")
    verify_pinned_module(
        d2_scan_mod, D2_ORIG_SHA256, "triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset.py"
    )

    if variant == "original":
        installed_d3 = import_installed_module(
            "triton_dist.kernels.nvidia.all_to_all_vdev_2d_offset_inter_node"
        )
        verify_pinned_module(
            installed_d3,
            D3_UPSTREAM_BODY_SHA256,
            "triton_dist/kernels/nvidia/all_to_all_vdev_2d_offset_inter_node.py",
        )
        mod = load_pinned_module(
            D3_ORIG_PATH,
            D3_ORIG_SHA256,
            "moe_a2a_inter_node_001_d3_original",
            "D3 original",
            upstream_body_sha256=D3_UPSTREAM_BODY_SHA256,
        )
    else:
        mod = load_pinned_module(
            D3_FIXED_PATH,
            D3_FIXED_SHA256,
            "moe_a2a_inter_node_001_d3_fixed",
            "D3 fixed",
        )

    triton_ver = str(triton.__version__)
    support_coop = bool(td_utils.support_launch_cooperative_grid())
    options_dict = dict(td_utils.launch_cooperative_grid_options())
    _say(
        rank,
        f"D3 variant={variant} ne={ne} grid_size={grid_size} local_world_size={local_world_size} "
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
            local_world_size=local_world_size,
            need_profile=False,
            overflow_factor=overflow_factor,
            max_token_num_per_rank=max_token_num_per_rank,
        )
        # Zero the symmetric payload buffer once before round 0 so unused slots start
        # at deterministic 0.0 rather than uninitialized NVSHMEM heap bytes.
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
        out_splits_r0_buf = torch.empty((nsplits,), dtype=torch.int32, device=device)
        out_splits_r1_buf = torch.empty((nsplits,), dtype=torch.int32, device=device)
        offsets_r0_buf = torch.empty((nsplits,), dtype=torch.int32, device=device)
        offsets_r1_buf = torch.empty((nsplits,), dtype=torch.int32, device=device)

        orig_kernel = mod.all_to_all_v_2d_inter_node_kernel
        observer = _LaunchObserver(orig_kernel)
        mod.all_to_all_v_2d_inter_node_kernel = observer
        try:
            _, send_r0, recv_r0 = mod.all_to_all_vdev_2d(
                ctx,
                input=inp_r0,
                output=out_r0_buf,
                in_splits=in_splits_r0,
                copy_to_symm_buffer=True,
                major_align=major_align,
                grid_size=grid_size,
                profiling=False,
            )
            out_splits_r0_buf.copy_(ctx.out_splits_offsets[:nsplits])
            offsets_r0_buf.copy_(ctx.out_splits_offsets[nsplits:2 * nsplits])

            _, send_r1, recv_r1 = mod.all_to_all_vdev_2d(
                ctx,
                input=inp_r1,
                output=out_r1_buf,
                in_splits=in_splits_r1,
                copy_to_symm_buffer=True,
                major_align=major_align,
                grid_size=grid_size,
                profiling=False,
            )
            out_splits_r1_buf.copy_(ctx.out_splits_offsets[:nsplits])
            offsets_r1_buf.copy_(ctx.out_splits_offsets[nsplits:2 * nsplits])
            torch.cuda.synchronize()
        finally:
            mod.all_to_all_v_2d_inter_node_kernel = orig_kernel

        launch_mode = _consistent_launch_mode(
            rank,
            ranks,
            triton_ver,
            support_coop,
            options_dict,
            observer.calls,
            "all_to_all_v_2d_inter_node_kernel",
        )
        d3_meta = [
            _scalar_int(send_r0),
            _scalar_int(recv_r0),
            _scalar_int(send_r1),
            _scalar_int(recv_r1),
            len(observer.calls),
            int(ctx.signal_pad_len),
        ]
        _say(rank, f"D3 variant={variant} launch_mode={launch_mode} d3_meta={d3_meta}")
        outputs["launch_mode"].copy_(torch.tensor(launch_mode, dtype=torch.int32, device=device))
        outputs["d3_meta"].copy_(torch.tensor(d3_meta, dtype=torch.int32, device=device))
        outputs["out_splits_r0"].copy_(out_splits_r0_buf)
        outputs["out_splits_r1"].copy_(out_splits_r1_buf)
        outputs["offsets_r0"].copy_(offsets_r0_buf)
        outputs["offsets_r1"].copy_(offsets_r1_buf)
        outputs["out_r0"].copy_(out_r0_buf)
        outputs["out_r1"].copy_(out_r1_buf)
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()
