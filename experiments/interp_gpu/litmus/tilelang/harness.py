"""Protocol-1 GPU launch harnesses for S8.3 TileLang and TileScale litmus batches (Refs #281).

- `run_tilelang(inputs, outputs, launch)`: single-GPU `mode="compare"` entrypoint
  for base TileLang `35850c06` (`TL-01`..`TL-10`), executing `trials` fresh kernel
  trials and recording every trial's outcome vector into `outputs["outcomes"]`.
- `run_tilescale(rank, ranks, inputs, outputs, launch)`: two-rank `mode="dist"`
  entrypoint for TileScale `71e71457` (`TS-01`, `TS-02`, `TS-04`..`TS-10`),
  verifying all 15 installed TileScale modules against `modules.json` before
  initializing `torch.distributed` or compiling, then executing `trials` fresh
  synchronized trials per repeat.

All installed `tilelang` / `tilelang.*` modules are resolved via literal
`importlib.import_module(...)` calls (never attribute submodule imports) so
parent-package shadowing cannot occur and `test_harness_sweep.py` passes cleanly.
"""
from hashlib import sha256
import importlib
import json
from pathlib import Path

from . import table, tilelang_kernels, tilescale_kernels

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

TILELANG_PIN = "35850c06875bcc84751417982bf7b4d662bafdbc"
TILESCALE_PIN = "71e71457d40ed6e6a2dad297936bfdbff21d104b"
DEFAULT_TILELANG_TRIALS = 64
DEFAULT_TILESCALE_TRIALS = 32
DEFAULT_TILESCALE_REPEATS = 3
SENTINEL_I32 = "0x80000000"
SENTINEL_I32_VALUE = -2147483648

TILESCALE_MODULES_JSON = (
    ROOT / "experiments/interp_gpu/batches/litmus-tilescale-001/modules.json"
)
TILESCALE_A07_DIR = ROOT / "experiments/interp_gpu/batches/tilescale-mutants-001"
TILESCALE_A07_HOST_FILES = ("harness.py", "launcher.py", "modules.json")


class LitmusCompileError(Exception):
    """Named with 'Compile' so `gpurun.run.child_main` maps it to COMPILE_ERROR_EXIT (3)."""


def tilescale_a07_host_pins(root: Path = ROOT) -> dict[str, str]:
    """Return the host file SHA-256 map expected by `gpurun.dist.tilescale_a07`."""
    base = Path(root) / "experiments/interp_gpu/batches/tilescale-mutants-001"
    return {
        name: sha256((base / name).read_bytes()).hexdigest()
        for name in TILESCALE_A07_HOST_FILES
    }


def verify_pinned_module(module, expected_sha256: str, label: str) -> None:
    """Verify an installed module's source file matches the pinned SHA-256 digest."""
    path = getattr(module, "__file__", None)
    if not path or not Path(path).is_file():
        raise ValueError(f"{label} has no inspectable __file__ source path")
    digest = sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"{label} differs from TileScale {TILESCALE_PIN}: "
            f"expected {expected_sha256}, got {digest}"
        )


def load_tilelang_runtime():
    """Import base TileLang runtime modules via literal `importlib.import_module`."""
    tilelang_mod = importlib.import_module("tilelang")
    lang_mod = importlib.import_module("tilelang.language")
    return tilelang_mod, lang_mod


def load_tilescale_runtime(modules_json: Path = TILESCALE_MODULES_JSON):
    """Import and SHA-256-verify all 15 pinned TileScale 71e71457 modules before use."""
    pins = json.loads(Path(modules_json).read_text(encoding="utf-8"))
    modules = (
        importlib.import_module("tilelang"),
        importlib.import_module("tilelang.jit"),
        importlib.import_module("tilelang.distributed"),
        importlib.import_module("tilelang.distributed.allocator"),
        importlib.import_module("tilelang.distributed.host"),
        importlib.import_module("tilelang.distributed.shared_memory"),
        importlib.import_module("tilelang.distributed.tensor"),
        importlib.import_module("tilelang.distributed.topology"),
        importlib.import_module("tilelang.utils.tensor"),
        importlib.import_module("tilelang.utils.target"),
        importlib.import_module("tilelang.language"),
        importlib.import_module("tilelang.language.distributed"),
        importlib.import_module("tilelang.language.distributed.common"),
        importlib.import_module("tilelang.language.distributed.comm"),
        importlib.import_module("tilelang.language.distributed.sync"),
    )
    by_name = {mod.__name__: mod for mod in modules}
    if set(by_name) != set(pins):
        raise ValueError("TileScale module inventory drift")
    for name, mod in by_name.items():
        verify_pinned_module(mod, pins[name], name)
    return (
        by_name["tilelang"],
        by_name["tilelang.language"],
        by_name["tilelang.distributed.host"],
    )


def _validate_common_launch(launch: dict, expected_frontend: str, root: Path = ROOT):
    if not isinstance(launch, dict):
        raise ValueError("launch specification must be a dict")
    if launch.get("frontend") != expected_frontend:
        raise ValueError(
            f"launch frontend mismatch: expected {expected_frontend!r}, got {launch.get('frontend')!r}"
        )
    if launch.get("table_sha256") != table.LITMUS_TABLE_SHA256:
        raise ValueError("launch table_sha256 differs from pinned LitmusTileLang.md")
    if launch.get("lean_sha256") != table.LITMUS_LEAN_SHA256:
        raise ValueError("launch lean_sha256 differs from pinned LitmusTileLang.lean")
    trials = launch.get("trials")
    if type(trials) is not int or trials < 1:
        raise ValueError(f"trials must be a positive int, got {trials!r}")
    rows = table.load_frontend_table(expected_frontend, root=root)
    row_id = launch.get("row_id")
    if row_id not in rows:
        raise ValueError(f"unknown {expected_frontend} litmus row_id {row_id!r}")
    row = rows[row_id]
    if not row.batch_runnable:
        raise ValueError(f"{row_id} is not runnable in this batch: {row.deferral_reason}")
    return row, trials


def _compile_tilelang(tilelang_mod, lang_mod, spec):
    try:
        prim_func = spec.builder(lang_mod)
        return tilelang_mod.compile(prim_func)
    except Exception as exc:
        raise LitmusCompileError(f"{spec.row_id}: TileLang compile failed") from exc


def _run_tilelang_trial(torch_mod, kernel, spec, device):
    mode = spec.mode
    if mode == "tma_single_out":
        a = torch_mod.zeros((16,), dtype=torch_mod.int32, device=device)
        a[0] = 42
        out = torch_mod.full((1,), SENTINEL_I32_VALUE, dtype=torch_mod.int32, device=device)
        kernel(a, out)
        return out
    if mode == "single_out":
        out = torch_mod.full((1,), SENTINEL_I32_VALUE, dtype=torch_mod.int32, device=device)
        kernel(out)
        return out
    if mode == "pipeline3":
        vals = torch_mod.tensor([11, 22, 33], dtype=torch_mod.int32, device=device)
        out = torch_mod.full((3,), SENTINEL_I32_VALUE, dtype=torch_mod.int32, device=device)
        kernel(vals, out)
        return out
    if mode == "parallel2":
        a = torch_mod.tensor([10, 20], dtype=torch_mod.int32, device=device)
        b = torch_mod.zeros((2,), dtype=torch_mod.int32, device=device)
        kernel(a, b)
        return b
    if mode == "parallel_alias":
        a = torch_mod.tensor([10, 20], dtype=torch_mod.int32, device=device)
        c = torch_mod.zeros((1,), dtype=torch_mod.int32, device=device)
        kernel(a, c)
        return c
    if mode == "acc_rmw":
        acc = torch_mod.tensor([2], dtype=torch_mod.int32, device=device)
        kernel(acc)
        return acc
    raise ValueError(f"unsupported TileLang trial mode {mode!r}")


def run_tilelang(inputs, outputs, launch, *, root: Path = ROOT):
    """Protocol-1 `mode='compare'` single-GPU runner for S8.3 TL-01..TL-10."""
    if inputs:
        raise ValueError("TileLang litmus tests take no host inputs")
    if launch.get("tilelang") != TILELANG_PIN:
        raise ValueError(
            f"TileLang pin mismatch: expected {TILELANG_PIN}, got {launch.get('tilelang')!r}"
        )
    row, trials = _validate_common_launch(launch, "tilelang", root=root)
    spec = tilelang_kernels.TILELANG_SPECS[row.row_id]
    if spec.output_width != row.output_width:
        raise ValueError(f"{row.row_id}: output width mismatch")

    torch_mod = importlib.import_module("torch")
    tilelang_mod, lang_mod = load_tilelang_runtime()
    kernel = _compile_tilelang(tilelang_mod, lang_mod, spec)

    out_buf = outputs["outcomes"]
    device = out_buf.device
    for trial in range(trials):
        result = _run_tilelang_trial(torch_mod, kernel, spec, device)
        torch_mod.cuda.synchronize()
        out_buf[trial].copy_(result)

    counts = torch_mod.tensor([trials, row.output_width], dtype=torch_mod.int32, device=device)
    outputs["meta_counts"].copy_(counts)
    torch_mod.cuda.synchronize()


def _compile_tilescale(tilelang_mod, lang_mod, group, spec):
    try:
        prim_func = spec.builder(lang_mod)
        return tilelang_mod.compile(prim_func, compile_once=True, compile_group=group)
    except Exception as exc:
        raise LitmusCompileError(f"{spec.row_id}: TileScale compile failed") from exc


def _run_tilescale_trials(
    torch_mod,
    dist_mod,
    tilelang_mod,
    allocator,
    group,
    kernel,
    spec,
    rank: int,
    trials: int,
    outputs: dict,
):
    mode = spec.mode
    out_buf = outputs["outcomes"]
    device = out_buf.device

    if mode == "put_flag_out":
        src = tilelang_mod.tensor((1,), torch_mod.int32, allocator=allocator)
        dst = tilelang_mod.tensor((1,), torch_mod.int32, allocator=allocator)
        flag = tilelang_mod.tensor((1,), torch_mod.int32, allocator=allocator)
        local_out = torch_mod.full((1,), SENTINEL_I32_VALUE, dtype=torch_mod.int32, device=device)
        for trial in range(trials):
            src.fill_(42 if rank == 0 else 0)
            dst.zero_()
            flag.zero_()
            local_out.fill_(SENTINEL_I32_VALUE)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            kernel(src, dst, flag, local_out)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            if rank == 1:
                out_buf[trial].copy_(local_out)
    elif mode in ("barrier_both_ranks", "barrier_rank1"):
        buf = tilelang_mod.tensor((1,), torch_mod.int32, allocator=allocator)
        barrier = tilelang_mod.tensor((2,), torch_mod.int32, allocator=allocator)
        local_out = torch_mod.full((1,), SENTINEL_I32_VALUE, dtype=torch_mod.int32, device=device)
        for trial in range(trials):
            buf.zero_()
            barrier.zero_()
            local_out.fill_(SENTINEL_I32_VALUE)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            kernel(buf, barrier, local_out)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            if mode == "barrier_both_ranks" or rank == 1:
                out_buf[trial].copy_(local_out)
    elif mode == "data_flag_out":
        data = tilelang_mod.tensor((1,), torch_mod.int32, allocator=allocator)
        flag = tilelang_mod.tensor((1,), torch_mod.int32, allocator=allocator)
        local_out = torch_mod.full((1,), SENTINEL_I32_VALUE, dtype=torch_mod.int32, device=device)
        for trial in range(trials):
            data.zero_()
            flag.zero_()
            local_out.fill_(SENTINEL_I32_VALUE)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            kernel(data, flag, local_out)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            if rank == 1:
                out_buf[trial].copy_(local_out)
    elif mode == "acc_atom_add_u32":
        # TileScale 71e71457 `T.atom_add` takes no `dst_pe` parameter
        # (`tilelang/language/distributed/comm.py:122-126`). Allocate with
        # `return_peers=True` (`docs/distributed_api_reference.md:155-161`,
        # `tilelang/distributed/allocator.py:670-686`) so both ranks pass
        # `acc_peers[1]` (rank 1's physical buffer mapped in each rank's VA).
        acc_peers = tilelang_mod.tensor(
            (1,), torch_mod.uint32, allocator=allocator, return_peers=True
        )
        target_acc = acc_peers[1]
        local_acc = acc_peers[rank]
        for trial in range(trials):
            local_acc.view(torch_mod.int32).fill_(2)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            kernel(target_acc)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            if rank == 1:
                out_buf[trial].copy_(target_acc.view(torch_mod.int32))
    elif mode == "acc_weak_rmw_i32":
        acc = tilelang_mod.tensor((1,), torch_mod.int32, allocator=allocator)
        for trial in range(trials):
            acc.fill_(2)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            kernel(acc)
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
            if rank == 1:
                out_buf[trial].copy_(acc)
    else:
        raise ValueError(f"unsupported TileScale trial mode {mode!r}")

    if mode == "barrier_both_ranks" or rank == 1:
        counts = torch_mod.tensor([trials, 1], dtype=torch_mod.int32, device=device)
        outputs["meta_counts"].copy_(counts)


def run_tilescale(
    rank,
    ranks,
    inputs,
    outputs,
    launch,
    *,
    root: Path = ROOT,
    modules_json: Path = TILESCALE_MODULES_JSON,
):
    """Protocol-1 `mode='dist'` two-rank runner for S8.3 TS-01, TS-02, TS-04..TS-10."""
    if ranks != 2 or rank not in (0, 1) or inputs:
        raise ValueError("TileScale litmus batch requires two local ranks and no host inputs")
    if launch.get("tilescale") != TILESCALE_PIN:
        raise ValueError(
            f"TileScale pin mismatch: expected {TILESCALE_PIN}, got {launch.get('tilescale')!r}"
        )
    row, trials = _validate_common_launch(launch, "tilescale", root=root)
    spec = tilescale_kernels.TILESCALE_SPECS[row.row_id]
    if not spec.batch_runnable or spec.ranks != ranks:
        raise ValueError(f"{row.row_id}: incompatible rank geometry ({spec.ranks} != {ranks})")

    torch_mod = importlib.import_module("torch")
    dist_mod = importlib.import_module("torch.distributed")
    tilelang_mod, lang_mod, host_mod = load_tilescale_runtime(modules_json=modules_json)

    actual, world, group = host_mod.init_dist(rank, ranks)
    try:
        if (actual, world) != (rank, ranks):
            raise ValueError(f"unexpected local topology: ({actual}, {world}) != ({rank}, {ranks})")
        allocator = tilelang_mod.get_allocator(
            size=2**20,
            device="cuda",
            is_distributed=True,
            local_rank=rank,
            num_local_ranks=ranks,
            group=group,
        )
        try:
            kernel = _compile_tilescale(tilelang_mod, lang_mod, group, spec)
            kernel.initialize(allocator=allocator)
            _run_tilescale_trials(
                torch_mod,
                dist_mod,
                tilelang_mod,
                allocator,
                group,
                kernel,
                spec,
                rank,
                trials,
                outputs,
            )
            torch_mod.cuda.synchronize()
            dist_mod.barrier(group)
        finally:
            allocator.close()
    finally:
        dist_mod.destroy_process_group()
