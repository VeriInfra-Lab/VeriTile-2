"""Per-rank harness for protocol-1 GPU batch `deepep-k23-barrier-exit-acquire-001` (Issue #2164).

Exercises the K23 `notify_dispatch_main` (`DD:37-120`, specifically the `DD:70`
in-kernel `T.barrier_blocks` handoff) directly on the pinned TileScale
`9ba8a605d347f600a95d0275e2639cb00122c084` CUDA template
(`src/tl_templates/cuda/sync.h:156-185`) with K23's own 3-CTA geometry
(`num_ranks + 1 = 3` blocks, `128` threads) and zero helper CTAs:

- `k23_dd70/plain_exit`: exact K23 `DD:70` handoff shape (`DD:61` `T.sync_blocks`
  -> `DD:66-68` `T.st` to `per_rank_buffer` and `per_expert_buffer` -> `DD:70`
  `T.barrier_blocks` plain exit -> `DD:73-86` plain loads of peer counts ->
  `DD:87` `T.sync_threads` -> `DD:94-97` metadata clears -> `DD:99` trial-boundary
  barrier; blocks `1..2` compute `channel_prefix_matrix` disjoint from count buffers).
- `k23_dd70/acquire_exit_control`: strictly identical control inserting
  `T.fence_sys()` + `T.sync_threads()` immediately after `DD:70` `T.barrier_blocks`.
- `k23_dd70/sync_blocks_control`: 3-CTA sensitivity control replacing `DD:70`
  `T.barrier_blocks` with `T.sync_blocks` (`tl::barrier_blocks<false>`, no entry
  or exit fence), with zero helper CTAs.

Outputs written by each rank:
- `topology` (`int32[6]`): `[rank, world_size, local_world_size, nnodes, local_rank, device]`
- `config` (`int32[11]`): `[rank, ranks, variant_code, num_ctas, threads,
  num_local_experts, num_channels, tokens_per_channel, n_trials, n_rounds, flags]`
  where `flags = (use_barrier_blocks << 0) | (exit_acquire_fence << 1)`.
- `stats` (`int64[10]`): `[total_trials_checked, total_peer_cells_checked,
  stale_trial_count, stale_cell_count, stale_prior_cell_count,
  stale_init_cell_count, stale_prev_trial_cell_count, other_mismatch_count,
  self_mismatch_count, aux_mismatch_count]`
- `first_witness` (`int64[8]`): `[round_idx, trial_idx, buffer_kind, slot_idx,
  expected_value, observed_value, prior_trial_or_neg, expected_prev_value]`
  where `buffer_kind` is `0` (`per_rank_buffer`) or `1` (`per_expert_buffer`),
  `prior_trial_or_neg` is `-1` (stale initial sentinel), `>= 0` (stale earlier
  trial index), or `-2` (unexpected other mismatch); all `-1` if `stale_cell_count == 0`.

Empirical GPU observations only; no ledger row changes until the result is judged.
Class 甲 (`undocumented reliance`) remains in effect unless the coordinator records
otherwise from the judged result.
"""
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

TILESCALE_COMMIT = "9ba8a605d347f600a95d0275e2639cb00122c084"
SYNC_H_SHA256 = "2e582f954447acefdedacabeffe035f859c55e4ed2210e093f421e054009edbf"
LDST_H_SHA256 = "0f0a0d5d9a964422b7c22e5333234fd6737cd0fd20524c1c5bd226b18a78da2e"
DISPATCH_PY_SHA256 = "39d35f641ecda641d75827edace3d0498c4a8788e78a614965aa586e992f2abb"

LIT_B11_REL = Path("tests/dist_litmus/b11_barrier_blocks_then_load.py")
LIT_B11_SHA256 = "f277cf7028a3755987264ef528f4eb3638bcb4230cd2728cc39ba3f41dc6fc29"

DEEPEP_SOURCE_SHA256_REL = Path("experiments/interp_gpu/deepep_v1/source-sha256.json")
DEEPEP_SOURCE_SHA256 = "f10042f188de45a5670ab97010eaeb66147eec1f54aca7b7bdd3f7f29f8079cf"

PINNED_REPO_SOURCES = (
    ("b11_barrier_blocks_then_load.py", LIT_B11_REL, LIT_B11_SHA256),
    ("deepep_v1/source-sha256.json", DEEPEP_SOURCE_SHA256_REL, DEEPEP_SOURCE_SHA256),
)

INIT_TAG_BASE = 0x10000000
INIT_ROUND_STRIDE = 0x02000000
INIT_RANK_STRIDE = 0x01000000

WRITE_TAG_BASE = 0x20000000
WRITE_ROUND_STRIDE = 0x10000000
WRITE_RANK_STRIDE = 0x08000000

SYMM_HEAP_BYTES = 2**25  # 32 MiB
COMPILE_PASS_CONFIGS = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}

VARIANT_SPECS = {
    "k23_plain_exit": {
        "code": 1,
        "num_ctas": 3,
        "use_barrier_blocks": True,
        "exit_acquire_fence": False,
    },
    "k23_acquire_exit_control": {
        "code": 2,
        "num_ctas": 3,
        "use_barrier_blocks": True,
        "exit_acquire_fence": True,
    },
    "k23_sync_blocks_control": {
        "code": 3,
        "num_ctas": 3,
        "use_barrier_blocks": False,
        "exit_acquire_fence": False,
    },
}


class K23CompileError(Exception):
    """Named with 'Compile' so gpurun.run.child_main maps compile failures to compile_error."""


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 digest of a pinned file."""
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
    """Verify pinned SHA-256 digests for repo LIT-b11 and DeepEP v1 manifest references."""
    base = Path(root)
    digests = {}
    for label, rel, expected in PINNED_REPO_SOURCES:
        digests[label] = verify_pinned_file(base / rel, expected, label)
    return digests


def verify_pinned_module(module, expected_sha256, label):
    """Verify an installed Python module's source file matches its pinned SHA-256."""
    mod_file = getattr(module, "__file__", None)
    if not mod_file:
        raise ValueError(f"installed {label} has no __file__ attribute")
    return verify_pinned_file(Path(mod_file), expected_sha256, label)


def load_module_pins(batch_dir=HERE):
    """Load and validate the sibling `modules.json` TileScale `9ba8a605` pin manifest."""
    data = json.loads((Path(batch_dir) / "modules.json").read_text())
    if data.get("tilescale_commit") != TILESCALE_COMMIT:
        raise ValueError(
            f"modules.json tilescale_commit {data.get('tilescale_commit')!r} != {TILESCALE_COMMIT!r}"
        )
    modules = data.get("modules")
    checkout_files = data.get("checkout_files")
    if not isinstance(modules, dict) or not modules:
        raise ValueError("modules.json missing modules map")
    if not isinstance(checkout_files, dict) or not checkout_files:
        raise ValueError("modules.json missing checkout_files map")
    if checkout_files.get("src/tl_templates/cuda/sync.h") != SYNC_H_SHA256:
        raise ValueError("modules.json sync.h pin drifted")
    if checkout_files.get("src/tl_templates/cuda/ldst.h") != LDST_H_SHA256:
        raise ValueError("modules.json ldst.h pin drifted")
    if checkout_files.get("examples/distributed/deepseek_deepep/intranode/dispatch.py") != DISPATCH_PY_SHA256:
        raise ValueError("modules.json dispatch.py pin drifted")
    return data


def load_pinned_runtime(batch_dir=HERE):
    """Import and SHA-256-verify the pinned TileScale `9ba8a605` Python modules and CUDA templates."""
    pins = load_module_pins(batch_dir)
    module_pins = pins["modules"]
    modules = (
        importlib.import_module("tilelang"),
        importlib.import_module("tilelang.jit"),
        importlib.import_module("tilelang.distributed"),
        importlib.import_module("tilelang.distributed.utils"),
        importlib.import_module("tilelang.utils.allocator"),
        importlib.import_module("tilelang.utils.tensor"),
        importlib.import_module("tilelang.language"),
        importlib.import_module("tilelang.language.builtin"),
        importlib.import_module("tilelang.language.distributed"),
        importlib.import_module("tilelang.language.distributed.common"),
    )
    imported = {mod.__name__: mod for mod in modules}
    if imported.keys() != module_pins.keys():
        raise ValueError("TileScale module pin inventory drift")
    for name, mod in imported.items():
        verify_pinned_module(mod, module_pins[name], name)

    tilelang = imported["tilelang"]
    checkout_root = Path(tilelang.__file__).resolve().parent.parent
    for rel, digest in pins["checkout_files"].items():
        verify_pinned_file(checkout_root / rel, digest, f"tilescale:{rel}")

    if (checkout_root / ".git").exists():
        head = subprocess.check_output(
            ["git", "-C", str(checkout_root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        if head != TILESCALE_COMMIT:
            raise ValueError(
                f"editable TileScale checkout HEAD is {head}, expected {TILESCALE_COMMIT}"
            )

    return tilelang, imported["tilelang.language"], imported["tilelang.distributed.utils"]


def load_kernels_module():
    """Import sibling `kernels.py` lazily so CPU-only imports need no GPU runtime."""
    mod_name = "deepep_k23_barrier_exit_acquire_001_kernels"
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


def encode_flags(use_barrier_blocks, exit_acquire_fence):
    """Pack boolean variant switches into a deterministic bitmask."""
    return (1 if use_barrier_blocks else 0) | ((1 if exit_acquire_fence else 0) << 1)


def init_tag_value(round_idx, writer_rank, slot_offset=0):
    """Compute the unique initial sentinel value for `(round_idx, writer_rank, slot_offset)`."""
    return INIT_TAG_BASE + round_idx * INIT_ROUND_STRIDE + writer_rank * INIT_RANK_STRIDE + slot_offset


def write_tag_base(round_idx, writer_rank):
    """Compute the base write tag for `(round_idx, writer_rank)`."""
    return WRITE_TAG_BASE + round_idx * WRITE_ROUND_STRIDE + writer_rank * WRITE_RANK_STRIDE


def write_tag_value(round_idx, writer_rank, trial_idx, slot_offset, slots_per_trial):
    """Compute the unique expected written value for `(round_idx, writer_rank, trial_idx, slot_offset)`."""
    return write_tag_base(round_idx, writer_rank) + trial_idx * slots_per_trial + slot_offset


def build_token_routing_pattern(round_idx, num_channels, tokens_per_channel):
    """Build deterministic `is_token_in_rank` matrix `[num_tokens, 2]` and expected prefix sums `[2, num_channels]`."""
    num_tokens = num_channels * tokens_per_channel
    routing = [[0, 0] for _ in range(num_tokens)]
    prefix = [[0] * num_channels, [0] * num_channels]
    for dst_r in (0, 1):
        running = 0
        for ch in range(num_channels):
            cnt = 0
            base = ch * tokens_per_channel
            for k in range(tokens_per_channel):
                tok = base + k
                val = 1 if ((tok + dst_r + round_idx) % 3 == 0) else 0
                routing[tok][dst_r] = val
                cnt += val
            running += cnt
            prefix[dst_r][ch] = running
    return routing, prefix


def validate_launch(rank, ranks, launch):
    """Validate rank environment and launch configuration against VARIANT_SPECS."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(
            f"deepep-k23-barrier-exit-acquire expects ranks == 2 and rank in (0, 1); "
            f"got rank={rank}, ranks={ranks}"
        )
    world = int(os.environ["WORLD_SIZE"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != ranks or local_world != ranks or local_rank != rank:
        raise ValueError(
            "deepep-k23-barrier-exit-acquire requires single-node 2-rank launch with "
            f"WORLD_SIZE==LOCAL_WORLD_SIZE==2 and LOCAL_RANK==RANK "
            f"(got world={world}, local_world={local_world}, local_rank={local_rank}, rank={rank})"
        )

    if launch.get("tilescale_commit") != TILESCALE_COMMIT:
        raise ValueError(
            f"launch tilescale_commit {launch.get('tilescale_commit')!r} != {TILESCALE_COMMIT!r}"
        )
    if launch.get("sync_h_sha256") != SYNC_H_SHA256:
        raise ValueError(
            f"launch sync_h_sha256 {launch.get('sync_h_sha256')!r} != {SYNC_H_SHA256!r}"
        )

    variant = launch.get("variant")
    if variant not in VARIANT_SPECS:
        raise ValueError(
            f"unsupported K23 variant {variant!r}; expected one of {sorted(VARIANT_SPECS)}"
        )
    spec = VARIANT_SPECS[variant]

    num_ctas = int(launch["num_ctas"])
    threads = int(launch["threads"])
    num_local_experts = int(launch["num_local_experts"])
    num_channels = int(launch["num_channels"])
    tokens_per_channel = int(launch["tokens_per_channel"])
    n_trials = int(launch["n_trials"])
    n_rounds = int(launch["n_rounds"])
    use_barrier_blocks = bool(launch["use_barrier_blocks"])
    exit_acquire_fence = bool(launch["exit_acquire_fence"])

    expected = (
        spec["num_ctas"],
        spec["use_barrier_blocks"],
        spec["exit_acquire_fence"],
    )
    actual = (
        num_ctas,
        use_barrier_blocks,
        exit_acquire_fence,
    )
    if actual != expected:
        raise ValueError(
            f"launch parameters for variant {variant!r} disagree with VARIANT_SPECS: "
            f"got {actual}, expected {expected}"
        )

    if num_ctas != ranks + 1:
        raise ValueError(f"K23 geometry requires num_ctas == ranks + 1 ({ranks + 1}), got {num_ctas}")
    if threads != 128:
        raise ValueError(f"K23 geometry requires threads == 128 (4 warps x 32 threads), got {threads}")
    if not (1 <= num_local_experts <= threads):
        raise ValueError(f"num_local_experts must be in [1, {threads}], got {num_local_experts}")
    if not (1 <= num_channels <= threads // 2):
        raise ValueError(f"num_channels must be in [1, {threads // 2}], got {num_channels}")
    if tokens_per_channel < 1:
        raise ValueError(f"tokens_per_channel must be >= 1, got {tokens_per_channel}")
    if n_trials < 1 or n_rounds < 1:
        raise ValueError(f"n_trials and n_rounds must be >= 1; got {n_trials}, {n_rounds}")

    slots_per_trial = 1 + num_local_experts
    if n_trials * slots_per_trial >= WRITE_RANK_STRIDE:
        raise ValueError("n_trials * slots_per_trial exceeds WRITE_RANK_STRIDE; tag collision risk")
    if INIT_TAG_BASE + n_rounds * INIT_ROUND_STRIDE >= WRITE_TAG_BASE:
        raise ValueError("n_rounds too large; init tags would collide with write tags")
    if WRITE_TAG_BASE + (n_rounds - 1) * WRITE_ROUND_STRIDE + WRITE_RANK_STRIDE + n_trials * slots_per_trial >= 0x7FFFFFFF:
        raise ValueError("n_rounds/n_trials too large for signed int32 payload tags")

    return {
        "variant": variant,
        "variant_code": spec["code"],
        "num_ctas": num_ctas,
        "threads": threads,
        "num_local_experts": num_local_experts,
        "num_channels": num_channels,
        "tokens_per_channel": tokens_per_channel,
        "slots_per_trial": slots_per_trial,
        "n_trials": n_trials,
        "n_rounds": n_rounds,
        "use_barrier_blocks": use_barrier_blocks,
        "exit_acquire_fence": exit_acquire_fence,
    }


def _compile_variant(tilelang, T, kernels, cfg):
    """Construct, compile, and verify lowered CUDA for the selected K23 variant."""
    builder = kernels.KERNEL_BUILDERS[cfg["variant"]]
    try:
        prim_func = builder(
            T,
            cfg["n_trials"],
            cfg["num_local_experts"],
            cfg["num_channels"],
            cfg["tokens_per_channel"],
            cfg["threads"],
            cfg["num_ctas"],
        )
        kernel = tilelang.compile(prim_func, pass_configs=dict(COMPILE_PASS_CONFIGS))
    except Exception as exc:
        raise K23CompileError(f"TileScale compile failed for {cfg['variant']}") from exc

    cuda_source = kernel.get_kernel_source()
    kernels.verify_generated_cuda(cfg["variant"], cuda_source)
    return kernel


def _say(rank, text):
    print(f"deepep-k23-barrier-exit-acquire rank {rank}: {text}", flush=True)


def run(rank, ranks, inputs, outputs, launch):
    """Execute one K23-shaped `T.barrier_blocks` exit-acquire test on a 2-GPU NVLink pair."""
    if inputs:
        raise ValueError("deepep-k23-barrier-exit-acquire expects no host inputs")
    verify_pinned_sources()
    cfg = validate_launch(rank, ranks, launch)

    import torch
    import torch.distributed as dist

    tilelang, T, dist_utils = load_pinned_runtime()
    kernels = load_kernels_module()

    # TileScale 9ba8a605 init_dist reads WORLD_SIZE/RANK as node count/node rank;
    # gpurun's tilescale-deepep launcher sets them per rank. Pop and restore cleanly.
    saved_env = {name: os.environ.pop(name) for name in ("RANK", "WORLD_SIZE")}
    try:
        actual_rank, actual_world, group = dist_utils.init_dist(rank, ranks)
    finally:
        os.environ.update(saved_env)

    allocator = None
    try:
        if (actual_rank, actual_world) != (rank, ranks) or (group.rank(), group.size()) != (rank, ranks):
            raise RuntimeError(
                f"distributed group rank/size {(actual_rank, actual_world, group.rank(), group.size())} "
                f"!= {(rank, ranks)}"
            )

        world = int(os.environ["WORLD_SIZE"])
        local_world = int(os.environ["LOCAL_WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        device_idx = int(torch.cuda.current_device())
        device = outputs["stats"].device
        peer = 1 - rank

        flags = encode_flags(cfg["use_barrier_blocks"], cfg["exit_acquire_fence"])
        topology_vals = [rank, world, local_world, world // local_world, local_rank, device_idx]
        config_vals = [
            rank,
            ranks,
            cfg["variant_code"],
            cfg["num_ctas"],
            cfg["threads"],
            cfg["num_local_experts"],
            cfg["num_channels"],
            cfg["tokens_per_channel"],
            cfg["n_trials"],
            cfg["n_rounds"],
            flags,
        ]
        outputs["topology"].copy_(torch.tensor(topology_vals, dtype=torch.int32, device=device))
        outputs["config"].copy_(torch.tensor(config_vals, dtype=torch.int32, device=device))

        _say(
            rank,
            f"variant={cfg['variant']} num_ctas={cfg['num_ctas']} threads={cfg['threads']} "
            f"local_experts={cfg['num_local_experts']} channels={cfg['num_channels']} "
            f"tokens_per_ch={cfg['tokens_per_channel']} n_trials={cfg['n_trials']} "
            f"n_rounds={cfg['n_rounds']} flags={flags} device={device_idx}",
        )

        allocator = tilelang.get_allocator(
            size=SYMM_HEAP_BYTES,
            device="cuda",
            is_distributed=True,
            local_rank=rank,
            num_local_ranks=ranks,
            group=group,
        )

        n_trials = cfg["n_trials"]
        n_rounds = cfg["n_rounds"]
        num_local_experts = cfg["num_local_experts"]
        num_channels = cfg["num_channels"]
        tokens_per_channel = cfg["tokens_per_channel"]
        slots_per_trial = cfg["slots_per_trial"]
        meta_words = num_channels * 2
        num_tokens = num_channels * tokens_per_channel

        per_rank_buffer = tilelang.tensor((2, 2), torch.int32, device="cuda", allocator=allocator)
        per_expert_buffer = tilelang.tensor(
            (2, num_local_experts), torch.int32, device="cuda", allocator=allocator
        )
        start_barrier = tilelang.tensor((2,), torch.int32, device="cuda", allocator=allocator)
        handoff_barrier = tilelang.tensor((2,), torch.int32, device="cuda", allocator=allocator)
        end_barrier = tilelang.tensor((2,), torch.int32, device="cuda", allocator=allocator)

        kernel = _compile_variant(tilelang, T, kernels, cfg)
        kernel.initialize(allocator=allocator)

        captured_rank = torch.empty((n_trials, 2), dtype=torch.int32, device=device)
        captured_expert = torch.empty((n_trials, 2 * num_local_experts), dtype=torch.int32, device=device)
        rank_prefix_sink = torch.empty((1,), dtype=torch.int32, device=device)
        expert_sum_sink = torch.empty((num_local_experts,), dtype=torch.int32, device=device)
        channel_meta = torch.empty((4, meta_words), dtype=torch.int32, device=device)
        is_token_in_rank = torch.empty((num_tokens, 2), dtype=torch.int32, device=device)
        channel_prefix_matrix = torch.empty((2, num_channels), dtype=torch.int32, device=device)

        trial_idx_vec = torch.arange(n_trials, dtype=torch.int64, device=device)
        trial_idx_col = trial_idx_vec.unsqueeze(1).expand(n_trials, num_local_experts)
        exp_slot_row = (torch.arange(num_local_experts, dtype=torch.int64, device=device) + 1).unsqueeze(0).expand(
            n_trials, num_local_experts
        )

        total_trials_checked = 0
        total_peer_cells_checked = 0
        stale_trial_count = 0
        stale_cell_count = 0
        stale_prior_cell_count = 0
        stale_init_cell_count = 0
        stale_prev_trial_cell_count = 0
        other_mismatch_count = 0
        self_mismatch_count = 0
        aux_mismatch_count = 0
        first_witness = [-1, -1, -1, -1, -1, -1, -1, -1]

        for round_idx in range(n_rounds):
            init_r0 = init_tag_value(round_idx, 0, 0)
            init_r1 = init_tag_value(round_idx, 1, 0)
            init_rank_rows = [[init_r0, init_r0], [init_r1, init_r1]]
            init_exp_rows = [
                [init_tag_value(round_idx, 0, 1 + e) for e in range(num_local_experts)],
                [init_tag_value(round_idx, 1, 1 + e) for e in range(num_local_experts)],
            ]
            per_rank_buffer.copy_(torch.tensor(init_rank_rows, dtype=torch.int32, device=device))
            per_expert_buffer.copy_(torch.tensor(init_exp_rows, dtype=torch.int32, device=device))

            start_barrier.zero_()
            handoff_barrier.zero_()
            end_barrier.zero_()
            captured_rank.fill_(-1)
            captured_expert.fill_(-1)
            rank_prefix_sink.fill_(-1)
            expert_sum_sink.fill_(-1)
            channel_meta.fill_(-1)
            channel_prefix_matrix.fill_(-1)

            routing_rows, expected_prefix_rows = build_token_routing_pattern(
                round_idx, num_channels, tokens_per_channel
            )
            is_token_in_rank.copy_(torch.tensor(routing_rows, dtype=torch.int32, device=device))
            expected_prefix = torch.tensor(expected_prefix_rows, dtype=torch.int32, device=device)

            tag_self = write_tag_base(round_idx, rank)
            tag_peer = write_tag_base(round_idx, peer)
            init_peer_base = init_tag_value(round_idx, peer, 0)

            torch.cuda.synchronize()
            dist.barrier(group)

            kernel(
                rank,
                tag_self,
                per_rank_buffer,
                per_expert_buffer,
                start_barrier,
                handoff_barrier,
                end_barrier,
                captured_rank,
                captured_expert,
                rank_prefix_sink,
                expert_sum_sink,
                channel_meta,
                is_token_in_rank,
                channel_prefix_matrix,
            )

            torch.cuda.synchronize()
            dist.barrier(group)

            # Check non-handoff K23 invariants: metadata clears and non-block-0 channel_prefix_matrix.
            aux_mismatch_count += int((channel_meta != 0).sum().item())
            aux_mismatch_count += int((channel_prefix_matrix != expected_prefix).sum().item())

            # Check self-written cells (intra-CTA visibility after barrier_blocks __syncthreads).
            self_rank_obs = captured_rank[:, rank].to(torch.int64)
            self_rank_exp = trial_idx_vec * slots_per_trial + tag_self
            self_mismatch_count += int((self_rank_obs != self_rank_exp).sum().item())

            self_exp_obs = captured_expert[:, rank * num_local_experts : (rank + 1) * num_local_experts].to(torch.int64)
            self_exp_exp = trial_idx_col * slots_per_trial + exp_slot_row + tag_self
            self_mismatch_count += int((self_exp_obs != self_exp_exp).sum().item())

            # Check peer-written cells across DD:70 (`per_rank_buffer` + `per_expert_buffer`).
            peer_rank_obs = captured_rank[:, peer].to(torch.int64)
            peer_rank_exp = trial_idx_vec * slots_per_trial + tag_peer
            rank_mis = peer_rank_obs != peer_rank_exp
            rank_stale_init = rank_mis & (peer_rank_obs == init_peer_base)
            rank_delta = peer_rank_obs - tag_peer
            rank_stale_prev = (
                rank_mis
                & (~rank_stale_init)
                & (rank_delta >= 0)
                & ((rank_delta % slots_per_trial) == 0)
                & ((rank_delta // slots_per_trial) < trial_idx_vec)
            )
            rank_other = rank_mis & (~rank_stale_init) & (~rank_stale_prev)

            peer_exp_obs = captured_expert[:, peer * num_local_experts : (peer + 1) * num_local_experts].to(torch.int64)
            peer_exp_exp = trial_idx_col * slots_per_trial + exp_slot_row + tag_peer
            peer_exp_init = exp_slot_row + init_peer_base
            exp_mis = peer_exp_obs != peer_exp_exp
            exp_stale_init = exp_mis & (peer_exp_obs == peer_exp_init)
            exp_delta = peer_exp_obs - tag_peer - exp_slot_row
            exp_stale_prev = (
                exp_mis
                & (~exp_stale_init)
                & (exp_delta >= 0)
                & ((exp_delta % slots_per_trial) == 0)
                & ((exp_delta // slots_per_trial) < trial_idx_col)
            )
            exp_other = exp_mis & (~exp_stale_init) & (~exp_stale_prev)

            round_rank_mis = int(rank_mis.sum().item())
            round_exp_mis = int(exp_mis.sum().item())
            round_stale_cells = round_rank_mis + round_exp_mis

            total_trials_checked += n_trials
            total_peer_cells_checked += n_trials * slots_per_trial

            if round_stale_cells > 0:
                trial_mis = rank_mis | exp_mis.any(dim=1)
                round_stale_trials = int(trial_mis.sum().item())
                round_stale_init = int(rank_stale_init.sum().item()) + int(exp_stale_init.sum().item())
                round_stale_prev = int(rank_stale_prev.sum().item()) + int(exp_stale_prev.sum().item())
                round_other = int(rank_other.sum().item()) + int(exp_other.sum().item())

                stale_trial_count += round_stale_trials
                stale_cell_count += round_stale_cells
                stale_init_cell_count += round_stale_init
                stale_prev_trial_cell_count += round_stale_prev
                stale_prior_cell_count += round_stale_init + round_stale_prev
                other_mismatch_count += round_other

                if first_witness[0] == -1:
                    t_idx = int(trial_mis.nonzero(as_tuple=False)[0, 0].item())
                    if bool(rank_mis[t_idx].item()):
                        buf_kind = 0
                        slot_idx = 0
                        obs_v = int(peer_rank_obs[t_idx].item())
                        exp_v = int(peer_rank_exp[t_idx].item())
                        init_v = init_peer_base
                    else:
                        buf_kind = 1
                        slot_idx = int(exp_mis[t_idx].nonzero(as_tuple=False)[0, 0].item())
                        obs_v = int(peer_exp_obs[t_idx, slot_idx].item())
                        exp_v = int(peer_exp_exp[t_idx, slot_idx].item())
                        init_v = init_peer_base + 1 + slot_idx

                    slot_offset = 0 if buf_kind == 0 else (1 + slot_idx)
                    if obs_v == init_v:
                        prior_trial = -1
                    else:
                        d_val = obs_v - tag_peer - slot_offset
                        if d_val >= 0 and (d_val % slots_per_trial) == 0 and (d_val // slots_per_trial) < t_idx:
                            prior_trial = int(d_val // slots_per_trial)
                        else:
                            prior_trial = -2
                    expected_prev = init_v if t_idx == 0 else (exp_v - slots_per_trial)
                    first_witness = [
                        int(round_idx),
                        int(t_idx),
                        int(buf_kind),
                        int(slot_idx),
                        int(exp_v),
                        int(obs_v),
                        int(prior_trial),
                        int(expected_prev),
                    ]

        stats_vals = [
            total_trials_checked,
            total_peer_cells_checked,
            stale_trial_count,
            stale_cell_count,
            stale_prior_cell_count,
            stale_init_cell_count,
            stale_prev_trial_cell_count,
            other_mismatch_count,
            self_mismatch_count,
            aux_mismatch_count,
        ]
        outputs["stats"].copy_(torch.tensor(stats_vals, dtype=torch.int64, device=device))
        outputs["first_witness"].copy_(torch.tensor(first_witness, dtype=torch.int64, device=device))
        _say(
            rank,
            f"variant={cfg['variant']} trials={total_trials_checked} "
            f"peer_cells={total_peer_cells_checked} stale_trials={stale_trial_count} "
            f"stale_cells={stale_cell_count} stale_prior={stale_prior_cell_count} "
            f"(init={stale_init_cell_count}, prev_trial={stale_prev_trial_cell_count}) "
            f"other={other_mismatch_count} self={self_mismatch_count} "
            f"aux={aux_mismatch_count} first_witness={first_witness}",
        )
    finally:
        if allocator is not None:
            try:
                torch.cuda.synchronize()
                dist.barrier(group)
            except Exception:
                pass
            if hasattr(allocator, "close"):
                allocator.close()
            elif hasattr(allocator, "_free"):
                allocator._free()
        dist.destroy_process_group()
