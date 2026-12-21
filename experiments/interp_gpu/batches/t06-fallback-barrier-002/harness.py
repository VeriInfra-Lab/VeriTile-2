"""Per-rank harness for protocol-1 GPU batch `t06-fallback-barrier-002` (supersedes `t06-fallback-barrier-001` for Issue #2532; original Issue #2496).

Exercises K15 (`barrier_all_intra_node_non_atomic_block`, `CO:184`) and its
inlined helper K16 (`_barrier_all_intra_node_non_atomic_once_block`, `CO:172`)
through the unmodified installed `triton_dist.kernels.nvidia.common_ops`
(`barrier_all_on_stream`, `CO:250-262`) on two H800 (`sm_90`) GPUs (`ranks=2`,
`nodes=1`, `env="triton-dist"`, Triton-distributed `7908e4ea`):

- **Pinned source verification before launch:** hashes both vendored T06
  references (`bench/dist/tutorials/T06/common_ops_fallback.py` and
  `bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py`) and the installed
  runtime modules (`triton_dist.utils` and `triton_dist.kernels.nvidia.common_ops`)
  by exact SHA-256 before initializing distributed state or launching kernels.
  Installed `triton_dist` submodules are loaded via `importlib.import_module`
  and immediately checked with `verify_pinned_module` before any attribute access.
- **Harness-only in-memory dispatch patch:** monkeypatches
  `supports_p2p_native_atomic` to return `False` in memory on the loaded
  modules only (restored unconditionally on exit; never editing any file on
  disk) so `barrier_all_on_stream` takes the K15/K16 non-atomic fallback branch
  even on an H800 NVLink pair where native P2P atomics are supported. Transparent
  observers verify at runtime that K15 (`barrier_all_intra_node_non_atomic_block`)
  is invoked `rounds` times, K11 (`barrier_all_intra_node_atomic_cas_block`) is
  invoked 0 times, and `ctx.target_value` advances from `1` to `1 + rounds`.
- **Two tests (`10` repeats each, `rounds = 2`, `n = ranks = 2`, `guard_words = 6`):**
  1. `t06_fallback_barrier/n_word_oob_repro`: models the pinned T06 host
     allocation (`BarrierAllContext(True)` allocates `n = 2` `int32` flag words
     at `T06:223` / `CO:241`) by placing a contiguous symmetric backing buffer
     of `n + guard_words = 8` `int32` words (`[0, 0]` followed by 6 nonzero
     guard canaries `[999001..999006]`) behind `ctx.symm_barrier = backing[:n]`.
     Because K15 executes K16 on bank 0 (`[0, n)`) and bank 1 (`[n, 2n)`) on
     every call, bank 1 writes past `n` and overwrites guard words `0..1`
     (buffer offsets `[2, 3]`) to `rounds = 2` while trailing guard words `2..5`
     stay untouched (`k15_host_n_word_allocation_oob`).
  2. `t06_fallback_barrier/two_n_word_control`: allocates `2*n + guard_words = 10`
     `int32` words (`[0, 0, 0, 0]` followed by `[999001..999006]`) and passes
     `ctx.symm_barrier = backing[:2*n]` through the identical 2-round
     `barrier_all_on_stream` sequence; all 6 guard words immediately after `2n`
     must remain untouched.
"""
from contextlib import ExitStack
from hashlib import sha256
import importlib
import os
from pathlib import Path
import types

BATCH_ID = "t06-fallback-barrier-002"
ROOT = Path(__file__).resolve().parents[4]

T06_FALLBACK_PATH = ROOT / "bench/dist/tutorials/T06/common_ops_fallback.py"
T06_FALLBACK_SHA256 = "fdd22a5e98e19a467746809857bceb1d9ad4d2bb7b5a1cee3f68e48240f36698"

T06_HOST_PATH = ROOT / "bench/dist/tutorials/T06/06-inter-node-reduce-scatter.py"
T06_HOST_SHA256 = "c1ce47290b0d0795b73bae0a65027684985824383e26b3822134c152aa70b8c1"

UTILS_SHA256 = "d2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba"
COMMON_OPS_SHA256 = "a75b45bc36093bdb477259c160fd2845bf7b128c6c05ac1f16357ccd35307979"

GUARD_WORDS = 6
GUARD_CANARY_BASE = 999000
DEFAULT_ROUNDS = 2


def guard_canaries(count=GUARD_WORDS):
    """Return distinct positive non-sentinel int32 guard words `[999001 ..]`."""
    if count < 1:
        raise ValueError(f"guard_words must be >= 1, got {count}")
    return [GUARD_CANARY_BASE + idx + 1 for idx in range(count)]


def verify_pinned_file(path, expected_sha256, label):
    """Verify the SHA-256 of a vendored repository source file before use."""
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


class _BarrierKernelObserver:
    """Transparent kernel proxy counting launches and recording grid and args."""

    def __init__(self, kernel):
        self._kernel = kernel
        self.calls = []

    def __getitem__(self, grid):
        launcher = self._kernel[grid]

        def wrapped(*args, **kwargs):
            self.calls.append((grid, args, dict(kwargs)))
            return launcher(*args, **kwargs)

        return wrapped

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def _say(rank, text):
    print(f"{BATCH_ID} rank {rank}: {text}", flush=True)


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
    """Per-rank protocol-1 entrypoint for `t06-fallback-barrier-002`."""
    del inputs
    if ranks != 2 or rank not in (0, 1):
        raise ValueError(
            f"{BATCH_ID} requires ranks == 2 and rank in (0, 1), got rank={rank}, ranks={ranks}"
        )
    variant = launch.get("variant")
    if variant not in ("n_word_oob_repro", "two_n_word_control"):
        raise ValueError(
            f"unsupported variant {variant!r}; expected 'n_word_oob_repro' or 'two_n_word_control'"
        )
    expected_alloc = ranks if variant == "n_word_oob_repro" else 2 * ranks
    alloc_words = int(launch["alloc_words"])
    guard_words = int(launch["guard_words"])
    rounds = int(launch["rounds"])
    if alloc_words != expected_alloc:
        raise ValueError(
            f"variant {variant!r} requires alloc_words == {expected_alloc}, got {alloc_words}"
        )
    if guard_words < ranks:
        raise ValueError(f"guard_words must be >= ranks ({ranks}), got {guard_words}")
    if rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {rounds}")

    verify_pinned_file(T06_FALLBACK_PATH, T06_FALLBACK_SHA256, "T06 common_ops_fallback.py")
    verify_pinned_file(T06_HOST_PATH, T06_HOST_SHA256, "T06 06-inter-node-reduce-scatter.py")

    import torch

    td_utils = importlib.import_module("triton_dist.utils")
    verify_pinned_module(td_utils, UTILS_SHA256, "triton_dist/utils.py")
    common_ops = importlib.import_module("triton_dist.kernels.nvidia.common_ops")
    verify_pinned_module(common_ops, COMMON_OPS_SHA256, "triton_dist/kernels/nvidia/common_ops.py")

    device = outputs["guard_final"].device
    expected_guard = guard_canaries(guard_words)

    with ExitStack() as stack:
        group = td_utils.initialize_distributed()
        stack.callback(td_utils.finalize_distributed)
        if (int(group.rank()), int(group.size())) != (rank, ranks):
            raise RuntimeError(
                f"group rank/size {(group.rank(), group.size())} != {(rank, ranks)}"
            )
        world, local_world_size = _record_topology(torch, group, outputs, device)
        if world != ranks or local_world_size != ranks:
            raise RuntimeError(
                f"single-node intra-node test requires world==local_world_size=={ranks}, "
                f"got world={world}, local_world_size={local_world_size}"
            )

        # Construct the unmodified pinned BarrierAllContext(True) and record its
        # native allocation width (CO:241 allocates `num_local_ranks` = n words).
        ctx = common_ops.BarrierAllContext(True)
        stack.callback(ctx.finalize)
        host_ctx_alloc_words = int(ctx.symm_barrier.numel())
        if int(ctx.num_local_ranks) != ranks or int(ctx.local_rank) != rank or int(ctx.rank) != rank:
            raise RuntimeError(
                f"unexpected BarrierAllContext fields: rank={ctx.rank}, "
                f"local_rank={ctx.local_rank}, num_local_ranks={ctx.num_local_ranks}"
            )
        if int(ctx.target_value) != 1:
            raise RuntimeError(f"expected initial ctx.target_value == 1, got {ctx.target_value}")
        if host_ctx_alloc_words != ranks:
            raise RuntimeError(
                f"expected unmodified BarrierAllContext(True) to allocate {ranks} words, "
                f"observed {host_ctx_alloc_words}"
            )

        # Allocate one contiguous symmetric backing tensor of `alloc_words + guard_words`
        # int32 words so out-of-bounds bank-1 writes land safely inside observable guard memory.
        backing = td_utils.nvshmem_create_tensor((alloc_words + guard_words,), torch.int32)
        stack.callback(td_utils.nvshmem_free_tensor_sync, backing)
        backing[:alloc_words].fill_(0)
        backing[alloc_words:].copy_(torch.tensor(expected_guard, dtype=torch.int32, device=device))

        symm_view = backing[:alloc_words]
        if (
            not symm_view.is_contiguous()
            or symm_view.data_ptr() != backing.data_ptr()
            or int(symm_view.numel()) != alloc_words
        ):
            raise RuntimeError(
                "symm_view must share contiguous base pointer with symmetric backing buffer"
            )

        stream = torch.cuda.current_stream()
        # Synchronize before K15 launch so both ranks finish guard-canary setup
        # before either rank can issue bank-1 remote stores.
        td_utils.nvshmem_barrier_all_on_stream(stream)
        torch.cuda.synchronize()

        orig_symm_barrier = ctx.symm_barrier
        ctx.symm_barrier = symm_view
        stack.callback(setattr, ctx, "symm_barrier", orig_symm_barrier)

        # Harness-only in-memory patch: force supports_p2p_native_atomic -> False
        # so barrier_all_on_stream dispatches K15/K16 without modifying files on disk.
        orig_common_p2p = common_ops.supports_p2p_native_atomic
        orig_utils_p2p = td_utils.supports_p2p_native_atomic
        orig_p2p_native_atomic = 1 if bool(orig_common_p2p()) else 0

        p2p_probe_calls = [0]

        def _force_no_p2p_native_atomic():
            p2p_probe_calls[0] += 1
            return False

        orig_non_atomic = common_ops.barrier_all_intra_node_non_atomic_block
        orig_atomic_cas = common_ops.barrier_all_intra_node_atomic_cas_block
        non_atomic_obs = _BarrierKernelObserver(orig_non_atomic)
        atomic_cas_obs = _BarrierKernelObserver(orig_atomic_cas)

        common_ops.supports_p2p_native_atomic = _force_no_p2p_native_atomic
        stack.callback(setattr, common_ops, "supports_p2p_native_atomic", orig_common_p2p)
        td_utils.supports_p2p_native_atomic = _force_no_p2p_native_atomic
        stack.callback(setattr, td_utils, "supports_p2p_native_atomic", orig_utils_p2p)
        common_ops.barrier_all_intra_node_non_atomic_block = non_atomic_obs
        stack.callback(setattr, common_ops, "barrier_all_intra_node_non_atomic_block", orig_non_atomic)
        common_ops.barrier_all_intra_node_atomic_cas_block = atomic_cas_obs
        stack.callback(setattr, common_ops, "barrier_all_intra_node_atomic_cas_block", orig_atomic_cas)

        patched_p2p_native_atomic = 1 if bool(common_ops.supports_p2p_native_atomic()) else 0
        if patched_p2p_native_atomic != 0:
            raise RuntimeError("supports_p2p_native_atomic monkeypatch did not return False")
        p2p_probe_calls[0] = 0

        for _ in range(rounds):
            common_ops.barrier_all_on_stream(ctx, stream)
        torch.cuda.synchronize()

        non_atomic_calls = len(non_atomic_obs.calls)
        atomic_cas_calls = len(atomic_cas_obs.calls)
        target_value_after = int(ctx.target_value)
        if p2p_probe_calls[0] != rounds:
            raise RuntimeError(
                f"expected {rounds} supports_p2p_native_atomic() dispatch checks, "
                f"observed {p2p_probe_calls[0]}"
            )
        if non_atomic_calls != rounds or atomic_cas_calls != 0:
            raise RuntimeError(
                f"expected K15 fallback dispatch ({rounds} non-atomic, 0 atomic_cas), "
                f"observed ({non_atomic_calls}, {atomic_cas_calls})"
            )
        if target_value_after != 1 + rounds:
            raise RuntimeError(
                f"expected ctx.target_value == {1 + rounds} after {rounds} fallback rounds, "
                f"observed {target_value_after}"
            )

        dispatch_vec = [
            int(rank),
            int(ranks),
            int(host_ctx_alloc_words),
            int(alloc_words),
            int(guard_words),
            int(orig_p2p_native_atomic),
            int(patched_p2p_native_atomic),
            int(non_atomic_calls),
            int(atomic_cas_calls),
            int(target_value_after),
        ]
        outputs["dispatch"].copy_(torch.tensor(dispatch_vec, dtype=torch.int32, device=device))
        outputs["flags_final"].copy_(backing[:alloc_words])
        outputs["guard_final"].copy_(backing[alloc_words:])

        # Wait until both ranks finish copying out of `backing` before freeing symmetric memory.
        td_utils.nvshmem_barrier_all_on_stream(stream)
        torch.cuda.synchronize()

        _say(
            rank,
            f"variant={variant} host_alloc={host_ctx_alloc_words} alloc={alloc_words} "
            f"guard={guard_words} orig_p2p_atomic={orig_p2p_native_atomic} "
            f"patched_p2p_atomic={patched_p2p_native_atomic} "
            f"non_atomic_calls={non_atomic_calls} atomic_cas_calls={atomic_cas_calls} "
            f"target_after={target_value_after}",
        )
