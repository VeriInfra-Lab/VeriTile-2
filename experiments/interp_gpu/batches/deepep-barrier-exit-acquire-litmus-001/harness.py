"""Per-rank harness for protocol-1 GPU batch `deepep-barrier-exit-acquire-litmus-001` (Issue #2132).

Exercises the candidate finding for DeepEP `T.barrier_blocks` exit acquire
(`LIT-b11`, K23 `DD:70` / `DD:99`, K24 `DD:208`) directly on the pinned
TileScale `9ba8a605d347f600a95d0275e2639cb00122c084` CUDA template
(`src/tl_templates/cuda/sync.h:156-185`):

- `lit_b11_direct/plain_exit`: 1-CTA direct LIT-b11 shape (`T.st(..., dst_pe=peer)`
  -> `T.barrier_blocks` -> plain load with no post-barrier fence).
- `lit_b11_direct/acquire_exit_control`: identical 1-CTA control inserting
  `T.fence_sys()` + `T.sync_threads()` immediately after `T.barrier_blocks`.
- `lit_b11_l1_stress/plain_exit`: `bx == 0` runs the exact `T.barrier_blocks`
  plain-exit handoff while co-resident reader helper CTAs (`bx >= 1`) continuously
  load only the read-only sector anchor word (`word 0` of each 32-byte L1 sector;
  never written by either rank) to re-populate reader SM L1 after `barrier_blocks`'s
  entry `memory_fence_sys()`, paired with per-trial writer arrival skew.
- `lit_b11_l1_stress/acquire_exit_control`: identical L1-stress control inserting
  `T.fence_sys()` + `T.sync_threads()` immediately after `T.barrier_blocks`.
- `lit_b11_l1_stress/sync_blocks_control`: sensitivity negative control replacing
  `T.barrier_blocks(handoff_barrier)` with `T.sync_blocks(handoff_barrier)`
  (`tl::barrier_blocks<false>`, no entry or exit fence).

Outputs written by each rank:
- `topology` (`int32[6]`): `[rank, world_size, local_world_size, nnodes, local_rank, device]`
- `config` (`int32[11]`): `[rank, ranks, variant_code, num_ctas, threads, n_sectors,
  sector_words, n_trials, n_rounds, writer_delay_step, flags]`
  where `flags = (use_barrier_blocks << 0) | (exit_acquire_fence << 1) | (enable_l1_stress << 2)`.
- `stats` (`int64[8]`): `[total_trials_checked, total_payload_cells_checked, stale_trial_count,
  stale_cell_count, stale_init_sentinel_count, other_mismatch_count, warmup_mismatch_count,
  anchor_mismatch_count]`
- `first_witness` (`int64[7]`): `[round_idx, trial_idx, word_idx, sector_idx,
  expected_value, observed_value, initial_sentinel]` (all `-1` if `stale_cell_count == 0`).

Empirical GPU observations only; no ledger row changes until the result is judged.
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
WRITE_TAG_BASE = 0x20000000
ROUND_TAG_STRIDE = 0x01000000

SYMM_HEAP_BYTES = 2**25  # 32 MiB
COMPILE_PASS_CONFIGS = {
    "tl.disable_tma_lower": True,
    "tl.disable_warp_specialized": True,
}

VARIANT_SPECS = {
    "direct_plain_exit": {
        "code": 1,
        "num_ctas": 1,
        "use_barrier_blocks": True,
        "exit_acquire_fence": False,
        "enable_l1_stress": False,
        "writer_delay_step": 0,
    },
    "direct_acquire_exit_control": {
        "code": 2,
        "num_ctas": 1,
        "use_barrier_blocks": True,
        "exit_acquire_fence": True,
        "enable_l1_stress": False,
        "writer_delay_step": 0,
    },
    "l1_stress_plain_exit": {
        "code": 3,
        "num_ctas": 264,
        "use_barrier_blocks": True,
        "exit_acquire_fence": False,
        "enable_l1_stress": True,
        "writer_delay_step": 8,
    },
    "l1_stress_acquire_exit_control": {
        "code": 4,
        "num_ctas": 264,
        "use_barrier_blocks": True,
        "exit_acquire_fence": True,
        "enable_l1_stress": True,
        "writer_delay_step": 8,
    },
    "l1_stress_sync_blocks_control": {
        "code": 5,
        "num_ctas": 264,
        "use_barrier_blocks": False,
        "exit_acquire_fence": False,
        "enable_l1_stress": True,
        "writer_delay_step": 8,
    },
}


class LitmusCompileError(Exception):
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
    mod_name = "deepep_barrier_exit_acquire_litmus_001_kernels"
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


def encode_flags(use_barrier_blocks, exit_acquire_fence, enable_l1_stress):
    """Pack boolean variant switches into a deterministic bitmask."""
    return (
        (1 if use_barrier_blocks else 0)
        | ((1 if exit_acquire_fence else 0) << 1)
        | ((1 if enable_l1_stress else 0) << 2)
    )


def validate_launch(rank, ranks, launch):
    """Validate rank environment and launch configuration against VARIANT_SPECS."""
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(
            f"deepep-barrier-exit-acquire-litmus expects ranks == 2 and rank in (0, 1); "
            f"got rank={rank}, ranks={ranks}"
        )
    world = int(os.environ["WORLD_SIZE"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != ranks or local_world != ranks or local_rank != rank:
        raise ValueError(
            "deepep-barrier-exit-acquire-litmus requires single-node 2-rank launch with "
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
            f"unsupported litmus variant {variant!r}; expected one of {sorted(VARIANT_SPECS)}"
        )
    spec = VARIANT_SPECS[variant]

    num_ctas = int(launch["num_ctas"])
    threads = int(launch["threads"])
    n_sectors = int(launch["n_sectors"])
    sector_words = int(launch["sector_words"])
    n_trials = int(launch["n_trials"])
    n_rounds = int(launch["n_rounds"])
    writer_delay_step = int(launch["writer_delay_step"])
    use_barrier_blocks = bool(launch["use_barrier_blocks"])
    exit_acquire_fence = bool(launch["exit_acquire_fence"])
    enable_l1_stress = bool(launch["enable_l1_stress"])

    expected = (
        spec["num_ctas"],
        spec["use_barrier_blocks"],
        spec["exit_acquire_fence"],
        spec["enable_l1_stress"],
        spec["writer_delay_step"],
    )
    actual = (
        num_ctas,
        use_barrier_blocks,
        exit_acquire_fence,
        enable_l1_stress,
        writer_delay_step,
    )
    if actual != expected:
        raise ValueError(
            f"launch parameters for variant {variant!r} disagree with VARIANT_SPECS: "
            f"got {actual}, expected {expected}"
        )

    if threads != 128:
        raise ValueError(f"threads must be 128 (4 warps x 32 threads), got {threads}")
    if sector_words != 8:
        raise ValueError(f"sector_words must be 8 (32-byte L1 sector), got {sector_words}")
    total_words = n_sectors * sector_words
    if n_sectors < 1 or n_sectors > threads or (total_words % threads) != 0:
        raise ValueError(
            f"n_sectors ({n_sectors}) must satisfy 1 <= n_sectors <= threads ({threads}) "
            f"and (n_sectors * sector_words) % threads == 0"
        )
    if n_trials < 1 or n_rounds < 2 or (n_rounds % 2) != 0:
        raise ValueError(
            f"n_trials must be >= 1 and n_rounds an even integer >= 2; got {n_trials}, {n_rounds}"
        )
    if n_trials * total_words >= ROUND_TAG_STRIDE:
        raise ValueError("n_trials * total_words exceeds ROUND_TAG_STRIDE; tag collision risk")
    if WRITE_TAG_BASE + n_rounds * ROUND_TAG_STRIDE >= 0x7FFFFFFF:
        raise ValueError("n_rounds too large for signed int32 payload tags")

    return {
        "variant": variant,
        "variant_code": spec["code"],
        "num_ctas": num_ctas,
        "threads": threads,
        "n_sectors": n_sectors,
        "sector_words": sector_words,
        "total_words": total_words,
        "n_trials": n_trials,
        "n_rounds": n_rounds,
        "writer_delay_step": writer_delay_step,
        "use_barrier_blocks": use_barrier_blocks,
        "exit_acquire_fence": exit_acquire_fence,
        "enable_l1_stress": enable_l1_stress,
    }


def _compile_variant(tilelang, T, kernels, cfg):
    """Construct, compile, and verify lowered CUDA for the selected litmus variant."""
    builder = kernels.KERNEL_BUILDERS[cfg["variant"]]
    try:
        prim_func = builder(
            T,
            cfg["n_trials"],
            cfg["n_sectors"],
            cfg["sector_words"],
            cfg["threads"],
            cfg["num_ctas"],
            cfg["writer_delay_step"],
        )
        kernel = tilelang.compile(prim_func, pass_configs=dict(COMPILE_PASS_CONFIGS))
    except Exception as exc:
        raise LitmusCompileError(f"TileScale compile failed for {cfg['variant']}") from exc

    cuda_source = kernel.get_kernel_source()
    kernels.verify_generated_cuda(cfg["variant"], cuda_source)
    return kernel


def _say(rank, text):
    print(f"deepep-barrier-exit-acquire-litmus rank {rank}: {text}", flush=True)


def run(rank, ranks, inputs, outputs, launch):
    """Execute one DeepEP `T.barrier_blocks` exit-acquire litmus test on a 2-GPU NVLink pair."""
    if inputs:
        raise ValueError("deepep-barrier-exit-acquire-litmus expects no host inputs")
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

        flags = encode_flags(
            cfg["use_barrier_blocks"],
            cfg["exit_acquire_fence"],
            cfg["enable_l1_stress"],
        )
        topology_vals = [rank, world, local_world, world // local_world, local_rank, device_idx]
        config_vals = [
            rank,
            ranks,
            cfg["variant_code"],
            cfg["num_ctas"],
            cfg["threads"],
            cfg["n_sectors"],
            cfg["sector_words"],
            cfg["n_trials"],
            cfg["n_rounds"],
            cfg["writer_delay_step"],
            flags,
        ]
        outputs["topology"].copy_(torch.tensor(topology_vals, dtype=torch.int32, device=device))
        outputs["config"].copy_(torch.tensor(config_vals, dtype=torch.int32, device=device))

        _say(
            rank,
            f"variant={cfg['variant']} num_ctas={cfg['num_ctas']} threads={cfg['threads']} "
            f"sectors={cfg['n_sectors']}x{cfg['sector_words']} n_trials={cfg['n_trials']} "
            f"n_rounds={cfg['n_rounds']} delay_step={cfg['writer_delay_step']} flags={flags} "
            f"device={device_idx}",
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
        n_sectors = cfg["n_sectors"]
        sector_words = cfg["sector_words"]
        total_words = cfg["total_words"]
        num_ctas = cfg["num_ctas"]
        enable_l1_stress = cfg["enable_l1_stress"]

        payload = tilelang.tensor((n_trials, total_words), torch.int32, device="cuda", allocator=allocator)
        ready_barrier = tilelang.tensor((2,), torch.int32, device="cuda", allocator=allocator)
        handoff_barrier = tilelang.tensor((2,), torch.int32, device="cuda", allocator=allocator)

        kernel = _compile_variant(tilelang, T, kernels, cfg)
        kernel.initialize(allocator=allocator)

        warmup_sink = torch.empty((n_trials, total_words), dtype=torch.int32, device=device)
        captured = torch.empty((n_trials, total_words), dtype=torch.int32, device=device)
        if enable_l1_stress:
            trial_progress = torch.full((1,), -1, dtype=torch.int32, device=device)
            anchor_sink = torch.zeros((num_ctas, n_sectors), dtype=torch.int32, device=device)
            delay_sink = torch.zeros((1,), dtype=torch.int32, device=device)

        flat_offsets = torch.arange(n_trials * total_words, dtype=torch.int32, device=device).reshape(
            n_trials, total_words
        )
        col_indices = torch.arange(total_words, dtype=torch.int32, device=device)
        anchor_col_mask = (col_indices % sector_words) == 0
        payload_col_mask = ~anchor_col_mask
        payload_mask_2d = payload_col_mask.unsqueeze(0).expand(n_trials, total_words)
        payload_words_per_trial = n_sectors * (sector_words - 1)

        total_trials_checked = 0
        total_payload_cells_checked = 0
        stale_trial_count = 0
        stale_cell_count = 0
        stale_init_sentinel_count = 0
        other_mismatch_count = 0
        warmup_mismatch_count = 0
        anchor_mismatch_count = 0
        first_witness = [-1, -1, -1, -1, -1, -1, -1]

        for round_idx in range(n_rounds):
            writer_rank = round_idx % 2
            init_tag = INIT_TAG_BASE + round_idx * ROUND_TAG_STRIDE
            write_tag = WRITE_TAG_BASE + round_idx * ROUND_TAG_STRIDE
            init_expected = flat_offsets + init_tag
            write_expected = flat_offsets + write_tag

            payload.copy_(init_expected)
            ready_barrier.zero_()
            handoff_barrier.zero_()
            warmup_sink.fill_(-1)
            captured.fill_(-1)
            if enable_l1_stress:
                trial_progress.fill_(-1)
                anchor_sink.zero_()
                delay_sink.zero_()

            torch.cuda.synchronize()
            dist.barrier(group)

            if enable_l1_stress:
                kernel(
                    rank,
                    writer_rank,
                    write_tag,
                    payload,
                    ready_barrier,
                    handoff_barrier,
                    warmup_sink,
                    captured,
                    trial_progress,
                    anchor_sink,
                    delay_sink,
                )
            else:
                kernel(
                    rank,
                    writer_rank,
                    write_tag,
                    payload,
                    ready_barrier,
                    handoff_barrier,
                    warmup_sink,
                    captured,
                )

            torch.cuda.synchronize()
            dist.barrier(group)

            if rank != writer_rank:
                warmup_mismatch_count += int((warmup_sink != init_expected).sum().item())
                anchor_mismatch_count += int(
                    (captured[:, anchor_col_mask] != init_expected[:, anchor_col_mask]).sum().item()
                )
                stale_mask = (captured != write_expected) & payload_mask_2d
                round_stale_cells = int(stale_mask.sum().item())
                total_trials_checked += n_trials
                total_payload_cells_checked += n_trials * payload_words_per_trial
                if round_stale_cells > 0:
                    round_stale_trials = int(stale_mask.any(dim=1).sum().item())
                    round_stale_init = int((stale_mask & (captured == init_expected)).sum().item())
                    stale_trial_count += round_stale_trials
                    stale_cell_count += round_stale_cells
                    stale_init_sentinel_count += round_stale_init
                    other_mismatch_count += round_stale_cells - round_stale_init
                    if first_witness[0] == -1:
                        flat_idx = int(stale_mask.reshape(-1).nonzero(as_tuple=False)[0, 0].item())
                        t_idx = flat_idx // total_words
                        w_idx = flat_idx % total_words
                        first_witness = [
                            int(round_idx),
                            int(t_idx),
                            int(w_idx),
                            int(w_idx // sector_words),
                            int(write_expected[t_idx, w_idx].item()),
                            int(captured[t_idx, w_idx].item()),
                            int(init_expected[t_idx, w_idx].item()),
                        ]

        stats_vals = [
            total_trials_checked,
            total_payload_cells_checked,
            stale_trial_count,
            stale_cell_count,
            stale_init_sentinel_count,
            other_mismatch_count,
            warmup_mismatch_count,
            anchor_mismatch_count,
        ]
        outputs["stats"].copy_(torch.tensor(stats_vals, dtype=torch.int64, device=device))
        outputs["first_witness"].copy_(torch.tensor(first_witness, dtype=torch.int64, device=device))
        _say(
            rank,
            f"variant={cfg['variant']} trials={total_trials_checked} "
            f"payload_cells={total_payload_cells_checked} stale_trials={stale_trial_count} "
            f"stale_cells={stale_cell_count} stale_init={stale_init_sentinel_count} "
            f"other_mismatch={other_mismatch_count} warmup_mismatch={warmup_mismatch_count} "
            f"anchor_mismatch={anchor_mismatch_count} first_witness={first_witness}",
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
