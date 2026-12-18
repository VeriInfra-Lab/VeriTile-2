"""Per-rank harness for protocol-1 GPU batch `moe-reduce-002` (Issue #2085; Refs #2073).

Empirically exercises D5 (`moe_reduce_ar`) nonpersistent grouped-GEMM K-tail
masked loads without `other=` on both the pinned original and pinned repaired
D5 source files on one NVLink pair of two H800 GPUs (`sm_90`, `world_size=2`,
single node, Triton-distributed `7908e4ea`):

- `variant == "original"`: `bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py`
- `variant == "fixed"`: `bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py`

In both files, `get_auto_triton_config` fixes `BLOCK_SIZE_K = 64` and the
nonpersistent producer `moe_gather_ar_grouped_gemm_kernel` (`persistent=False`,
lines 381-388) executes masked loads `tl.load(a_ptrs, mask=...)` and
`tl.load(b_ptrs, mask=...)` without `other=0.0`. This batch runs:

- Control case (`K = 64`, `K % 64 == 0`, zero masked-off K-tail lanes)
- K-tail cases (`K = 72`, `72 % 64 == 8`, 16-byte-aligned row stride; and
  `K = 65`, `65 % 64 == 1`, 2-byte-aligned row stride)

using deterministic exact `{-1.0, +1.0}` BF16 inputs and `expert_weight = 1.0`
so every GEMM, top-k reduction, and cross-rank allreduce intermediate is an
exact integer in `[-256, 256]` representable in BF16 with zero rounding.

Every repository source file and every installed `triton_dist` `7908e4ea`
module is imported via `importlib.import_module` and verified by exact SHA-256
through `verify_pinned_module` before any attribute lookup or kernel launch.
Each rank transparently wraps `reduce_topk_allreduce_kernel` with
`_LaunchObserver` to record the exact 10-element `int32` `launch_mode` vector:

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

# Pinned repository D5 source files (exact SHA-256 on disk; upstream commit 7908e4ea).
UPSTREAM_COMMIT = "7908e4ea9010bb2238f9f05b28c904fd4b71c60a"

D5_ORIG_PATH = ROOT / "bench/dist/moe/moe_reduce_ar/moe_reduce_ar.py"
D5_ORIG_SHA256 = "eb6db5e0dde75a6aa4fa90c838c392bc7ee6828382869144570d54558c5bb488"

D5_FIXED_PATH = ROOT / "bench/dist/moe/moe_reduce_ar/moe_reduce_ar_fixed.py"
D5_FIXED_SHA256 = "503ebdbe02cde28dd06a8b1cd4673717694dd7df09e3aea07839b499e2772a79"

# Pinned installed Triton-distributed 7908e4ea runtime modules.
TD_UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"
TD_COMMON_OPS_SHA256 = "a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979"
TD_MOE_UTILS_SHA256 = "889221ccb732ea9e34992cc65aabe28251f3cec0c8eb46d8023291b9652d450d"

BLOCK_SIZE_K = 64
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
    """Verify SHA-256 and load a pinned repository Python source file by path."""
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


def _validate_single_node_env(rank, ranks):
    if ranks != 2 or not (0 <= rank < ranks):
        raise ValueError(
            f"D5 requires ranks == 2 and 0 <= rank < 2 (got rank={rank}, ranks={ranks})"
        )
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if local_world != ranks or local_rank != rank:
        raise ValueError(
            "D5 expects single-node launch with LOCAL_WORLD_SIZE==WORLD_SIZE "
            f"and LOCAL_RANK==RANK (got local_rank={local_rank}, local_world={local_world}, "
            f"rank={rank}, ranks={ranks})"
        )


def _say(rank, text):
    print(f"moe-reduce-002 rank {rank}: {text}", flush=True)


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


def _validate_geometry(launch):
    if launch.get("row") != "D5":
        raise ValueError(f"unexpected launch row marker: {launch.get('row')!r}; expected 'D5'")
    variant = launch.get("variant")
    if variant not in ("original", "fixed"):
        raise ValueError(f"D5: unsupported variant {variant!r}; expected 'original' or 'fixed'")
    path = launch.get("path")
    if path != "allreduce":
        raise ValueError(f"D5: unsupported path {path!r}; expected 'allreduce'")
    role = launch.get("role")
    if role not in ("control", "ktail"):
        raise ValueError(f"D5: unsupported role {role!r}; expected 'control' or 'ktail'")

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
    persistent = bool(launch.get("persistent", False))

    if persistent:
        raise ValueError("D5 K-tail batch requires persistent=False (nonpersistent producer)")
    if ntokens <= 0 or ntokens != ntokens_logical * tok_repeat:
        raise ValueError(f"D5: ntokens={ntokens} != ntokens_logical*tok_repeat")
    if n_dim <= 0 or n_dim != n_logical * col_repeat:
        raise ValueError(f"D5: N={n_dim} != N_logical*col_repeat")
    if topk < 1 or num_experts < 1:
        raise ValueError(f"D5: invalid topk={topk}, num_experts={num_experts}")
    if k_dim < BLOCK_SIZE_K:
        raise ValueError(f"D5: K={k_dim} must be >= BLOCK_SIZE_K={BLOCK_SIZE_K}")
    if role == "control" and k_dim % BLOCK_SIZE_K != 0:
        raise ValueError(f"D5 control requires K % {BLOCK_SIZE_K} == 0, got K={k_dim}")
    if role == "ktail" and k_dim % BLOCK_SIZE_K == 0:
        raise ValueError(f"D5 ktail requires K % {BLOCK_SIZE_K} != 0, got K={k_dim}")
    if n_chunks < 1 or n_dim % (n_chunks * 128) != 0:
        raise ValueError(f"D5: N={n_dim} must be divisible by n_chunks*128 (n_chunks={n_chunks})")
    if rounds < 1:
        raise ValueError(f"D5: rounds must be >= 1, got {rounds}")
    if ntokens * topk < num_experts:
        raise ValueError(f"D5: M={ntokens * topk} must be >= num_experts={num_experts}")

    return {
        "variant": variant,
        "path": path,
        "role": role,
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
        "persistent": persistent,
    }


def _expand_exact_inputs(torch, rank, inputs, geom):
    """Expand pinned {0, 1} int8 codes into exact {-1.0, +1.0} BF16 D5 inputs."""
    x_codes = inputs["x_codes"][rank]
    w_codes = inputs["w_codes"][rank]
    ce_logical = inputs["chosen_experts"][rank]

    k_dim = geom["K"]
    exp_x = (geom["ntokens_logical"], geom["topk"], k_dim)
    exp_w = (geom["num_experts"], k_dim, geom["N_logical"])
    exp_ce = (geom["ntokens_logical"], geom["topk"])
    if tuple(x_codes.shape) != exp_x:
        raise ValueError(f"unexpected x_codes[rank] shape {tuple(x_codes.shape)} != {exp_x}")
    if tuple(w_codes.shape) != exp_w:
        raise ValueError(f"unexpected w_codes[rank] shape {tuple(w_codes.shape)} != {exp_w}")
    if tuple(ce_logical.shape) != exp_ce:
        raise ValueError(f"unexpected chosen_experts[rank] shape {tuple(ce_logical.shape)} != {exp_ce}")

    # Deterministic exact {-1.0, +1.0} mapping:
    # - k in [0, 8) and [64, K): 2 * code - 1 in {-1.0, +1.0}
    # - k in [8, 48): x = +1.0, w = +1.0 (40 lanes contributing +40)
    # - k in [48, 64): x = -1.0, w = +1.0 (16 lanes contributing -16)
    # Net contribution over k in [0, 64) is in [+16, +32]; every slot, local
    # top-k sum, and 2-rank allreduce sum stays an exact integer in [8, 160],
    # representable bit-for-bit in BF16 (all integers in [-256, 256] are exact).
    x_bf16 = (x_codes.to(torch.float32) * 2.0 - 1.0).to(torch.bfloat16)
    x_bf16[:, :, 8:48] = 1.0
    x_bf16[:, :, 48:64] = -1.0

    w_bf16 = (w_codes.to(torch.float32) * 2.0 - 1.0).to(torch.bfloat16)
    w_bf16[:, 8:64, :] = 1.0

    x = (
        x_bf16
        .repeat_interleave(geom["tok_repeat"], dim=0)
        .reshape(geom["M"], k_dim)
        .contiguous()
    )
    weights = (
        w_bf16
        .repeat_interleave(geom["col_repeat"], dim=2)
        .contiguous()
    )
    chosen_experts = ce_logical.repeat_interleave(geom["tok_repeat"], dim=0).contiguous()
    expert_weight = torch.ones((geom["M"],), dtype=torch.float32, device=x.device)
    return x, weights, chosen_experts, expert_weight


def _extract_consistent_launch_mode(
    rank, ranks, triton_ver, support_coop, options_dict, calls, rounds, kernel_name
):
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


def run(rank, ranks, inputs, outputs, launch):
    """Per-rank gpurun entrypoint exercising D5 (`moe_reduce_ar`) K-tail behavior."""
    _validate_single_node_env(rank, ranks)
    geom = _validate_geometry(launch)

    import torch
    import triton

    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, TD_UTILS_SHA256, "triton_dist/utils.py")
    common_ops = importlib.import_module("triton_dist.kernels.nvidia.common_ops")
    verify_pinned_module(common_ops, TD_COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")
    td_moe_utils = importlib.import_module("triton_dist.kernels.nvidia.moe_utils")
    verify_pinned_module(td_moe_utils, TD_MOE_UTILS_SHA256, "triton_dist/kernels/nvidia/moe_utils.py")

    if geom["variant"] == "original":
        mod = load_pinned_module(
            D5_ORIG_PATH,
            D5_ORIG_SHA256,
            "moe_reduce_002_d5_original",
            "D5 original moe_reduce_ar.py",
        )
    else:
        mod = load_pinned_module(
            D5_FIXED_PATH,
            D5_FIXED_SHA256,
            "moe_reduce_002_d5_fixed",
            "D5 repaired moe_reduce_ar_fixed.py",
        )

    triton_ver = str(triton.__version__)
    support_coop = bool(td_utils.support_launch_cooperative_grid())
    options_dict = dict(td_utils.launch_cooperative_grid_options())
    kernel_attr = "reduce_topk_allreduce_kernel"
    _say(
        rank,
        f"row=D5 variant={geom['variant']} role={geom['role']} K={geom['K']} "
        f"triton={triton_ver} support_launch_cooperative_grid={support_coop} "
        f"launch_cooperative_grid_options={options_dict}",
    )

    device = outputs["reduced"].device
    group = td_utils.initialize_distributed()
    ctx = None
    try:
        if group is not None and hasattr(group, "rank") and hasattr(group, "size"):
            if (int(group.rank()), int(group.size())) != (rank, ranks):
                raise ValueError("D5 runtime rank/world disagrees with launcher")

        x, weights, chosen_experts, expert_weight = _expand_exact_inputs(torch, rank, inputs, geom)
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
            rank,
            ranks,
            triton_ver,
            support_coop,
            options_dict,
            observer.calls,
            geom["rounds"],
            kernel_attr,
        )
        _say(
            rank,
            f"row=D5 variant={geom['variant']} role={geom['role']} K={geom['K']} "
            f"launch_mode={values}",
        )
        outputs["reduced"].copy_(out)
        outputs["launch_mode"].copy_(torch.tensor(values, dtype=torch.int32, device=device))
    finally:
        if ctx is not None:
            ctx.finalize()
        td_utils.finalize_distributed()
