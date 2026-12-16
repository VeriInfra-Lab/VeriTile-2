"""Per-rank harnesses for protocol-1 GPU batch `moe-reduce-001` (Issue #1923).

Runs both the pinned original and the pinned repaired files for:

- **D4 (`moe_reduce_rs`)**:
  - `bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py` (original)
  - `bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py` (repaired: moves
    `ctx.gemm_done_flag.zero_()` before `ctx.reduce_stream.wait_stream(...)`,
    uses `acq_rel` on producer and ring last-arriver counters, and inserts
    `libshmem_device.fence()` inside the ring last-arriver branch before
    `libshmem_device.signal_op`)
  - Exercises BOTH the **a2a** (`reduce_topk_reduce_scatter_a2a_intra_node_kernel`,
    grid `(16,)`, `use_cooperative=True`) and **ring**
    (`reduce_topk_reduce_scatter_ring_intra_node_kernel`, grid `(6,)`) paths
    through `run_moe_reduce_rs` on two consecutive calls (`rounds=2`) per
    fresh repeat so context reuse (`ctx.gemm_done_flag`) and warm-JIT stream
    overlap are exercised.
- **D5 (`moe_reduce_ar`)**:
  - `bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py` (original)
  - `bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py` (repaired: uses
    `acq_rel` on both producer tile counters and inserts a pre-publish
    `barrier_on_this_grid` before `if pid == 0:` in `reduce_topk_allreduce_kernel`)
  - Exercises `run_moe_reduce_ar` (`reduce_topk_allreduce_kernel`, grid `(32,)`,
    `use_cooperative=True`) on two consecutive calls (`rounds=2`) per fresh
    repeat.

Every repository source file and every pinned installed `triton_dist` 7908e4ea
module is verified by exact SHA-256 before loading or launching. Each rank
wraps only the primary consumer kernel binding in-process with `_LaunchObserver`
to record the exact 10-element `int32` `launch_mode` vector (matching
`moe-coop-launch-002`):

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

# Pinned repository files (exact SHA-256 on disk).
D4_ORIG_PATH = ROOT / "bench/dist/moe/moe_reduce_rs/moe_reduce_rs.py"
D4_ORIG_SHA256 = "7b85b48a923a55ca2215c253833969dd139fa019831adc6ffa4705124eae7333"

D4_FIXED_PATH = ROOT / "bench/dist/moe/moe_reduce_rs/moe_reduce_rs_fixed.py"
D4_FIXED_SHA256 = "50b26519e1fc042b02df69b9f79e99977c92cc2071c9c13bb9b21a88733efa79"

D4_MOE_UTILS_PATH = ROOT / "bench/dist/moe/moe_reduce_rs/moe_utils.py"
D4_MOE_UTILS_SHA256 = "d493cce28c3df4d50935f932b3cd799a9d5a867ebf6457a1e2ade4645c4d7d4b"

D5_ORIG_PATH = ROOT / "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py"
D5_ORIG_SHA256 = "eb6db5e0dde75a6aa4fa90c838c392bc7ee6828382869144570d54558c5bb488"

D5_FIXED_PATH = ROOT / "bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py"
D5_FIXED_SHA256 = "503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79"

# Pinned installed Triton-distributed 7908e4ea modules.
TD_UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"
TD_COMMON_OPS_SHA256 = "a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979"
TD_MOE_UTILS_SHA256 = "889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d"

_VERSION_RE = re.compile(r"^\s*(\d+)\.(\d+)")


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a pinned repository source file before loading it."""
    path = Path(path)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {digest}"
        )
    return path


def verify_pinned_module(module, expected_sha256, label):
    """Verify an installed module source file matches Triton-distributed 7908e4ea."""
    path = Path(module.__file__)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"installed {label} differs from Triton-distributed 7908e4ea: "
            f"expected {expected_sha256}, got {digest}"
        )
    return digest


def load_module(path, expected_sha256, module_name, label):
    """Verify SHA-256 and load a repository Python source file by path."""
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
            elif isinstance(grid, int):
                grid_x = int(grid)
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
        raise ValueError(
            f"{label} requires ranks == 2 and 0 <= rank < 2 (got rank={rank}, ranks={ranks})"
        )
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if local_world != ranks or local_rank != rank:
        raise ValueError(
            f"{label} expects single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE "
            f"and LOCAL_RANK==RANK (got local_rank={local_rank}, local_world={local_world}, "
            f"rank={rank}, ranks={ranks})"
        )


def _say(rank, text):
    print(f"moe-reduce-001 rank {rank}: {text}", flush=True)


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


def _validate_geometry(launch, row):
    variant = launch.get("variant")
    path = launch.get("path")
    if variant not in ("original", "fixed"):
        raise ValueError(f"{row}: unsupported variant {variant!r}; expected 'original' or 'fixed'")
    if row == "D4" and path not in ("a2a", "ring"):
        raise ValueError(f"D4: unsupported path {path!r}; expected 'a2a' or 'ring'")
    if row == "D5" and path != "allreduce":
        raise ValueError(f"D5: unsupported path {path!r}; expected 'allreduce'")

    ntokens = int(launch["ntokens"])
    ntokens_logical = int(launch["ntokens_logical"])
    tok_repeat = int(launch["tok_repeat"])
    topk = int(launch["topk"])
    num_experts = int(launch["num_experts"])
    k_dim = int(launch["K"])
    n_dim = int(launch["N"])
    n_logical = int(launch["N_logical"])
    col_repeat = int(launch["col_repeat"])
    n_chunks = int(launch["n_chunks"])
    rounds = int(launch.get("rounds", 2))
    input_scale = float(launch["input_scale"])
    persistent = bool(launch.get("persistent", False))

    if ntokens <= 0 or ntokens != ntokens_logical * tok_repeat:
        raise ValueError(f"{row}: ntokens={ntokens} != ntokens_logical*tok_repeat")
    if n_dim <= 0 or n_dim != n_logical * col_repeat:
        raise ValueError(f"{row}: N={n_dim} != N_logical*col_repeat")
    if topk < 1 or num_experts < 1 or k_dim <= 0 or k_dim % 64 != 0:
        raise ValueError(f"{row}: invalid topk={topk}, num_experts={num_experts}, K={k_dim}")
    if n_chunks < 1 or n_dim % (n_chunks * 128) != 0:
        raise ValueError(f"{row}: N={n_dim} must be divisible by n_chunks*128 (n_chunks={n_chunks})")
    if rounds < 1:
        raise ValueError(f"{row}: rounds must be >= 1, got {rounds}")
    if input_scale <= 0.0:
        raise ValueError(f"{row}: input_scale must be > 0, got {input_scale}")
    if row == "D4":
        if ntokens % 2 != 0:
            raise ValueError(f"D4: ntokens={ntokens} must be divisible by 2 ranks")
        if (ntokens * topk) % 1024 != 0:
            raise ValueError(
                f"D4: M={ntokens * topk} must be a multiple of 1024 for calc_gather_scatter_index_v2_kernel"
            )
    if ntokens * topk < num_experts:
        raise ValueError(f"{row}: M={ntokens * topk} must be >= num_experts={num_experts}")

    return {
        "variant": variant,
        "path": path,
        "ntokens": ntokens,
        "ntokens_logical": ntokens_logical,
        "tok_repeat": tok_repeat,
        "topk": topk,
        "M": ntokens * topk,
        "num_experts": num_experts,
        "K": k_dim,
        "N": n_dim,
        "N_logical": n_logical,
        "col_repeat": col_repeat,
        "n_chunks": n_chunks,
        "rounds": rounds,
        "input_scale": input_scale,
        "persistent": persistent,
    }


def _expand_rank_inputs(torch, rank, inputs, geom):
    x_logical = inputs["x"][rank]
    w_logical = inputs["weights"][rank]
    ce_logical = inputs["chosen_experts"][rank]
    ew_logical = inputs["expert_weight"][rank]

    exp_x = (geom["ntokens_logical"], geom["topk"], geom["K"])
    exp_w = (geom["num_experts"], geom["K"], geom["N_logical"])
    exp_ce = (geom["ntokens_logical"], geom["topk"])
    if tuple(x_logical.shape) != exp_x:
        raise ValueError(f"unexpected x[rank] shape {tuple(x_logical.shape)} != {exp_x}")
    if tuple(w_logical.shape) != exp_w:
        raise ValueError(f"unexpected weights[rank] shape {tuple(w_logical.shape)} != {exp_w}")
    if tuple(ce_logical.shape) != exp_ce or tuple(ew_logical.shape) != exp_ce:
        raise ValueError(
            f"unexpected routing shapes chosen_experts={tuple(ce_logical.shape)}, "
            f"expert_weight={tuple(ew_logical.shape)}, expected {exp_ce}"
        )

    scale = geom["input_scale"]
    x = (
        (x_logical * scale)
        .to(torch.bfloat16)
        .repeat_interleave(geom["tok_repeat"], dim=0)
        .reshape(geom["M"], geom["K"])
        .contiguous()
    )
    weights = (
        (w_logical * scale)
        .to(torch.bfloat16)
        .repeat_interleave(geom["col_repeat"], dim=2)
        .contiguous()
    )
    chosen_experts = ce_logical.repeat_interleave(geom["tok_repeat"], dim=0).contiguous()
    expert_weight = (
        (ew_logical * scale)
        .to(torch.float32)
        .repeat_interleave(geom["tok_repeat"], dim=0)
        .reshape(geom["M"])
        .contiguous()
    )
    return x, weights, chosen_experts, expert_weight


def _verify_triton_dist_pins(td_utils, common_ops, td_moe_utils):
    verify_pinned_module(td_utils, TD_UTILS_SHA256, "triton_dist/utils.py")
    verify_pinned_module(common_ops, TD_COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")
    verify_pinned_module(td_moe_utils, TD_MOE_UTILS_SHA256, "triton_dist/kernels/nvidia/moe_utils.py")
    verify_pinned_file(D4_MOE_UTILS_PATH, D4_MOE_UTILS_SHA256, "bench/dist/moe/moe_reduce_rs/moe_utils.py")


def _extract_consistent_launch_mode(rank, ranks, triton_ver, support_coop, options_dict, calls, rounds, kernel_name):
    if len(calls) != rounds:
        raise RuntimeError(
            f"expected {rounds} launch(es) of {kernel_name}, observed {len(calls)}"
        )
    vectors = [
        _build_launch_mode(rank, ranks, triton_ver, support_coop, options_dict, rec)
        for rec in calls
    ]
    if any(vec != vectors[0] for vec in vectors[1:]):
        raise RuntimeError(
            f"inconsistent launch_mode across rounds for {kernel_name}: {vectors}"
        )
    return vectors[-1]


def run_d4(rank, ranks, inputs, outputs, launch):
    """Run pinned D4 (`moe_reduce_rs.py` or `moe_reduce_rs_fixed.py`) on a2a or ring path."""
    _validate_single_node_env(rank, ranks, "D4")
    if launch.get("row") != "D4":
        raise ValueError(f"unexpected D4 launch row marker: {launch.get('row')!r}")
    geom = _validate_geometry(launch, "D4")

    import torch
    import triton
    import triton_dist.utils as td_utils
    import triton_dist.kernels.nvidia.common_ops as common_ops
    import triton_dist.kernels.nvidia.moe_utils as td_moe_utils

    _verify_triton_dist_pins(td_utils, common_ops, td_moe_utils)

    if geom["variant"] == "original":
        mod = load_module(
            D4_ORIG_PATH, D4_ORIG_SHA256,
            "moe_reduce_001_d4_original", "D4 original moe_reduce_rs.py",
        )
    else:
        mod = load_module(
            D4_FIXED_PATH, D4_FIXED_SHA256,
            "moe_reduce_001_d4_fixed", "D4 repaired moe_reduce_rs_fixed.py",
        )

    triton_ver = str(triton.__version__)
    support_coop = bool(td_utils.support_launch_cooperative_grid())
    options_dict = dict(td_utils.launch_cooperative_grid_options())
    kernel_attr = (
        "reduce_topk_reduce_scatter_a2a_intra_node_kernel"
        if geom["path"] == "a2a"
        else "reduce_topk_reduce_scatter_ring_intra_node_kernel"
    )
    _say(
        rank,
        f"row=D4 variant={geom['variant']} path={geom['path']} triton={triton_ver} "
        f"support_launch_cooperative_grid={support_coop} "
        f"launch_cooperative_grid_options={options_dict}",
    )

    device = outputs["reduced"].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if group is not None and hasattr(group, "rank") and hasattr(group, "size"):
            if (group.rank(), group.size()) != (rank, ranks):
                raise ValueError("D4 runtime rank/world disagrees with launcher")

        x, weights, chosen_experts, expert_weight = _expand_rank_inputs(torch, rank, inputs, geom)
        ctx = mod.create_moe_rs_context(
            rank=rank,
            world_size=ranks,
            local_world_size=ranks,
            max_token_num=geom["M"],
            hidden_dim=geom["N"],
            num_experts=geom["num_experts"],
            topk=geom["topk"],
            input_dtype=torch.bfloat16,
            n_chunks_max=max(8, geom["n_chunks"]),
        )

        orig_fullmesh = mod.has_fullmesh_nvlink
        orig_kernel = getattr(mod, kernel_attr)
        observer = _LaunchObserver(orig_kernel)
        select_a2a = geom["path"] == "a2a"
        mod.has_fullmesh_nvlink = lambda: select_a2a
        setattr(mod, kernel_attr, observer)
        try:
            out = None
            for round_idx in range(geom["rounds"]):
                x_round = torch.zeros_like(x) if round_idx < geom["rounds"] - 1 else x
                out = mod.run_moe_reduce_rs(
                    x_round,
                    weights,
                    chosen_experts,
                    expert_weight,
                    ctx,
                    n_chunks=geom["n_chunks"],
                    persistent=geom["persistent"],
                )
                # Quiescent point between calls isolates D4 ledger row F08
                # (`stale_flag_allows_early_scatter`: gemm_done_flag reset order)
                # from unproved cross-rank inter-call buffer/signal reuse.
                td_utils.nvshmem_barrier_all_on_stream(torch.cuda.current_stream())
                torch.cuda.synchronize()
        finally:
            setattr(mod, kernel_attr, orig_kernel)
            mod.has_fullmesh_nvlink = orig_fullmesh

        values = _extract_consistent_launch_mode(
            rank, ranks, triton_ver, support_coop, options_dict,
            observer.calls, geom["rounds"], kernel_attr,
        )
        _say(rank, f"row=D4 variant={geom['variant']} path={geom['path']} launch_mode={values}")
        outputs["reduced"].copy_(out)
        outputs["launch_mode"].copy_(torch.tensor(values, dtype=torch.int32, device=device))
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()


def run_d5(rank, ranks, inputs, outputs, launch):
    """Run pinned D5 (`moe_reduce_ar.py` or `moe_reduce_ar_fixed.py`) via `run_moe_reduce_ar`."""
    _validate_single_node_env(rank, ranks, "D5")
    if launch.get("row") != "D5":
        raise ValueError(f"unexpected D5 launch row marker: {launch.get('row')!r}")
    geom = _validate_geometry(launch, "D5")

    import torch
    import triton
    import triton_dist.utils as td_utils
    import triton_dist.kernels.nvidia.common_ops as common_ops
    import triton_dist.kernels.nvidia.moe_utils as td_moe_utils

    _verify_triton_dist_pins(td_utils, common_ops, td_moe_utils)

    if geom["variant"] == "original":
        mod = load_module(
            D5_ORIG_PATH, D5_ORIG_SHA256,
            "moe_reduce_001_d5_original", "D5 original moe_reduce_ar.py",
        )
    else:
        mod = load_module(
            D5_FIXED_PATH, D5_FIXED_SHA256,
            "moe_reduce_001_d5_fixed", "D5 repaired moe_reduce_ar_fixed.py",
        )

    triton_ver = str(triton.__version__)
    support_coop = bool(td_utils.support_launch_cooperative_grid())
    options_dict = dict(td_utils.launch_cooperative_grid_options())
    kernel_attr = "reduce_topk_allreduce_kernel"
    _say(
        rank,
        f"row=D5 variant={geom['variant']} path={geom['path']} triton={triton_ver} "
        f"support_launch_cooperative_grid={support_coop} "
        f"launch_cooperative_grid_options={options_dict}",
    )

    device = outputs["reduced"].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if group is not None and hasattr(group, "rank") and hasattr(group, "size"):
            if (group.rank(), group.size()) != (rank, ranks):
                raise ValueError("D5 runtime rank/world disagrees with launcher")

        x, weights, chosen_experts, expert_weight = _expand_rank_inputs(torch, rank, inputs, geom)
        ctx = mod.create_moe_ar_context(
            rank=rank,
            world_size=ranks,
            local_world_size=ranks,
            max_token_num=geom["M"],
            hidden_dim=geom["N"],
            num_experts=geom["num_experts"],
            topk=geom["topk"],
            input_dtype=torch.bfloat16,
            n_chunks_max=max(8, geom["n_chunks"]),
        )

        orig_kernel = getattr(mod, kernel_attr)
        observer = _LaunchObserver(orig_kernel)
        setattr(mod, kernel_attr, observer)
        try:
            out = None
            for round_idx in range(geom["rounds"]):
                x_round = torch.zeros_like(x) if round_idx < geom["rounds"] - 1 else x
                out = mod.run_moe_reduce_ar(
                    x_round,
                    weights,
                    chosen_experts,
                    expert_weight,
                    ctx,
                    n_chunks=geom["n_chunks"],
                    persistent=geom["persistent"],
                )
                torch.cuda.synchronize()
        finally:
            setattr(mod, kernel_attr, orig_kernel)

        values = _extract_consistent_launch_mode(
            rank, ranks, triton_ver, support_coop, options_dict,
            observer.calls, geom["rounds"], kernel_attr,
        )
        _say(rank, f"row=D5 variant={geom['variant']} path={geom['path']} launch_mode={values}")
        outputs["reduced"].copy_(out)
        outputs["launch_mode"].copy_(torch.tensor(values, dtype=torch.int32, device=device))
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()


def run(rank, ranks, inputs, outputs, launch):
    """Per-rank gpurun entrypoint dispatching D4 (`moe_reduce_rs`) and D5 (`moe_reduce_ar`)."""
    row = launch.get("row")
    if row == "D4":
        return run_d4(rank, ranks, inputs, outputs, launch)
    if row == "D5":
        return run_d5(rank, ranks, inputs, outputs, launch)
    raise ValueError(f"unsupported row selector {row!r}; expected 'D4' or 'D5'")
