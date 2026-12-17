"""Per-rank distributed GPU harnesses for Tutorial 01 (original and fixed) and Tutorial 02.

Each entry follows the protocol-v1 `dist` interface (`documents/GpuExchangeProtocol.md`):

    run_tutorial01(rank, ranks, inputs, outputs, launch)
    run_tutorial02(rank, ranks, inputs, outputs, launch)

Source binding:
- `tutorial01/original` loads `tutorials/01-distributed-notify-wait.py` unchanged from the
  editable `triton_dist` checkout at pin `7908e4ea` after verifying its SHA-256.
- `tutorial01/fixed` loads `bench/dist/tutorials/T01/01-distributed-notify-wait-fixed.py`
  (Appendix A scope-consistent variant) after verifying its SHA-256.
- `tutorial02/original` and `tutorial02/cp_engine` load `tutorials/02-intra-node-allgather.py`
  unchanged from the editable `triton_dist` checkout at pin `7908e4ea` after verifying its SHA-256.
- `tutorial02/fixed` loads `bench/dist/tutorials/T02/02-intra-node-allgather-fixed.py`
  (repaired host dispatch excluding self-transfer and pre-initializing the own ready flag)
  after verifying its SHA-256.

No tutorial source is copied here and no original tutorial is edited. Both tutorial 01 files
run `main()` unconditionally at top level, so every source file is loaded via `definitions()`,
which executes only top-level imports, classes and function definitions while preserving the
original file path and AST line numbers for Triton JIT source inspection. The installed
`triton_dist/utils.py` runtime module is also verified by exact SHA-256 (`UTILS_SHA256`,
Triton-distributed `7908e4ea`) via `verify_pinned_module` before loading or using it.
"""
import ast
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[3]

UTILS_SHA256 = 'd2b8db838d277ad29c0c6634300e856570899f91481a7f0974630a40e54d85ba'

T01_ORIGINAL_NAME = '01-distributed-notify-wait.py'
T01_ORIGINAL_SHA256 = 'e14944ca567312c74923e3fd5750301c3a6914a034f8c3c37d7c742dd384c913'
T01_FIXED_REL = Path('bench/dist/tutorials/T01/01-distributed-notify-wait-fixed.py')
T01_FIXED_SHA256 = '70bcc8e9831a1334685df455c598722065c9a67539bf5c8b1a69b1fa809875d2'

T02_ORIGINAL_NAME = '02-intra-node-allgather.py'
T02_ORIGINAL_SHA256 = '803f0cbbefe90d695b808cc88802fe0f807663e6e64125b87cf25eb761a72757'
T02_FIXED_REL = Path('bench/dist/tutorials/T02/02-intra-node-allgather-fixed.py')
T02_FIXED_SHA256 = 'b0ea4fb03c9ed90d1fb6bfa277045f0ff0e37f2912af370b2724bb59aad1620d'

T01_DEFAULTS = {
    'num_inputs': 2025,
    'queue_size': 32,
    'block_size': 128,
    'num_producer_sms': 16,
    'num_consumer_sms': 4,
    'num_warps': 4,
}


def tutorial_file(name):
    """Path to `tutorials/<name>` in the pinned editable `triton_dist` checkout."""
    from gpurun import dist
    script = dist.launch_script()
    if script is None:
        raise ValueError('scripts/launch.sh not found beside an editable install of triton_dist')
    return script.parents[1] / 'tutorials' / name


def definitions(path):
    """Execute only top-level imports, classes and functions of `path`, keeping line numbers."""
    path = Path(path)
    tree = ast.parse(path.read_bytes(), str(path))
    tree.body = [node for node in tree.body
                 if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef))]
    module = types.ModuleType('dist_tutorial_defs_' + ''.join(c if c.isalnum() else '_' for c in path.stem))
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), 'exec'), module.__dict__)
    return module


def verify_pinned_module(module, expected_sha256, label):
    """Verify an installed runtime module matches Triton-distributed 7908e4ea."""
    mod_file = getattr(module, '__file__', None)
    if not mod_file:
        raise ValueError(f'installed {label} has no inspectable source file (__file__)')
    path = Path(mod_file)
    if not path.is_file():
        raise ValueError(f'installed {label} source file not found at {path.name}')
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(
            f'installed {label} differs from Triton-distributed 7908e4ea: '
            f'expected {expected_sha256}, got {actual}'
        )
    return actual


def _checked_definitions(path, expected_sha256, label):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'{label}: source file not found at {path.name}')
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f'{label}: source SHA-256 differs from pinned revision ({actual} != {expected_sha256})')
    return definitions(path)


def pinned_t01_kernel(variant):
    """Return the verified `producer_consumer_kernel` for `original` or `fixed`."""
    if variant == 'original':
        mod = _checked_definitions(tutorial_file(T01_ORIGINAL_NAME), T01_ORIGINAL_SHA256, 'tutorial 01 original')
        return mod.producer_consumer_kernel
    if variant == 'fixed':
        mod = _checked_definitions(ROOT / T01_FIXED_REL, T01_FIXED_SHA256, 'tutorial 01 fixed')
        return mod.producer_consumer_kernel
    raise ValueError(f'unknown tutorial 01 variant {variant!r}')


def pinned_t02_module(variant):
    """Return the verified tutorial 02 definitions module for `original`, `fixed`, or `cp_engine`."""
    if variant in ('original', 'cp_engine'):
        return _checked_definitions(tutorial_file(T02_ORIGINAL_NAME), T02_ORIGINAL_SHA256, 'tutorial 02 original')
    if variant == 'fixed':
        return _checked_definitions(ROOT / T02_FIXED_REL, T02_FIXED_SHA256, 'tutorial 02 fixed')
    raise ValueError(f'unknown tutorial 02 variant {variant!r}')


def _check_positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')
    return value


def _check_intranode_ranks(rank, ranks):
    if type(ranks) is not int or not (2 <= ranks <= 8):
        raise ValueError(f'distributed tutorial runs require 2..8 ranks, got {ranks!r}')
    if type(rank) is not int or not (0 <= rank < ranks):
        raise ValueError(f'invalid rank {rank!r} for world size {ranks}')
    local_world = os.environ.get('LOCAL_WORLD_SIZE')
    if local_world is not None and int(local_world) != ranks:
        raise ValueError(f'intra-node tutorial requires LOCAL_WORLD_SIZE == {ranks}, got {local_world}')


def _run_tutorial01(rank, ranks, inputs, outputs, launch, *, kernel_loader=None):
    """Run Tutorial 01 (`original`, `fixed`, or an explicit pinned mutant loader) on `ranks` intra-node GPUs."""
    _check_intranode_ranks(rank, ranks)
    variant = launch.get('variant')
    if variant not in ('original', 'fixed'):
        raise ValueError(f'tutorial 01 launch.variant must be original or fixed, got {variant!r}')
    num_inputs = _check_positive_int(launch.get('num_inputs', T01_DEFAULTS['num_inputs']), 'num_inputs')
    queue_size = _check_positive_int(launch.get('queue_size', T01_DEFAULTS['queue_size']), 'queue_size')
    block_size = _check_positive_int(launch.get('block_size', T01_DEFAULTS['block_size']), 'block_size')
    num_producers = _check_positive_int(launch.get('num_producer_sms', T01_DEFAULTS['num_producer_sms']),
                                        'num_producer_sms')
    num_consumers = _check_positive_int(launch.get('num_consumer_sms', T01_DEFAULTS['num_consumer_sms']),
                                        'num_consumer_sms')
    num_warps = _check_positive_int(launch.get('num_warps', T01_DEFAULTS['num_warps']), 'num_warps')

    send_key = f'send{rank}'
    if send_key not in inputs or 'received' not in outputs or 'signal' not in outputs:
        raise ValueError(f'tutorial 01 requires input {send_key!r} and outputs received, signal')

    import torch

    td_utils = importlib.import_module('triton_dist.utils')
    verify_pinned_module(td_utils, UTILS_SHA256, 'triton_dist/utils.py')
    NVSHMEM_SIGNAL_DTYPE = td_utils.NVSHMEM_SIGNAL_DTYPE
    finalize_distributed = td_utils.finalize_distributed
    initialize_distributed = td_utils.initialize_distributed
    nvshmem_barrier_all_on_stream = td_utils.nvshmem_barrier_all_on_stream
    nvshmem_create_tensor = td_utils.nvshmem_create_tensor
    nvshmem_free_tensor_sync = td_utils.nvshmem_free_tensor_sync

    loader = pinned_t01_kernel if kernel_loader is None else kernel_loader
    kernel = loader(variant)

    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('runtime rank/world disagrees with the launcher')
        queue = nvshmem_create_tensor((queue_size * block_size,), torch.float32)
        try:
            signal = nvshmem_create_tensor((queue_size,), NVSHMEM_SIGNAL_DTYPE)
            try:
                queue.fill_(-1)
                signal.fill_(0)
                stream = torch.cuda.current_stream()
                nvshmem_barrier_all_on_stream(stream)
                kernel[(num_producers + num_consumers,)](
                    rank,
                    ranks,
                    inputs[send_key],
                    outputs['received'],
                    num_inputs,
                    queue,
                    signal,
                    queue_size,
                    block_size,
                    num_producers,
                    num_consumers,
                    num_warps=num_warps,
                )
                nvshmem_barrier_all_on_stream(stream)
                torch.cuda.synchronize()
                outputs['signal'].copy_(signal)
            finally:
                nvshmem_free_tensor_sync(signal)
        finally:
            nvshmem_free_tensor_sync(queue)
    finally:
        finalize_distributed()


def run_tutorial01(rank, ranks, inputs, outputs, launch):
    """Run Tutorial 01 (`original` or `fixed`) on `ranks` intra-node GPUs."""
    return _run_tutorial01(rank, ranks, inputs, outputs, launch)


def run_tutorial02(rank, ranks, inputs, outputs, launch):
    """Run Tutorial 02 (`original`, `fixed`, or `cp_engine`) on `ranks` intra-node GPUs."""
    _check_intranode_ranks(rank, ranks)
    variant = launch.get('variant')
    if variant not in ('original', 'fixed', 'cp_engine'):
        raise ValueError(f'tutorial 02 launch.variant must be original, fixed, or cp_engine, got {variant!r}')
    rows = _check_positive_int(launch.get('M'), 'M')
    cols = _check_positive_int(launch.get('N'), 'N')
    if rows % ranks != 0:
        raise ValueError(f'tutorial 02 requires M ({rows}) divisible by ranks ({ranks})')
    signal_target = _check_positive_int(launch.get('signal_target', 1), 'signal_target')
    if variant == 'cp_engine' and signal_target != 1:
        raise ValueError('tutorial 02 cp_engine writes signal value 1')
    if 'x' not in inputs or 'gathered' not in outputs or 'signal' not in outputs:
        raise ValueError('tutorial 02 requires input x and outputs gathered, signal')

    import torch

    td_utils = importlib.import_module('triton_dist.utils')
    verify_pinned_module(td_utils, UTILS_SHA256, 'triton_dist/utils.py')
    NVSHMEM_SIGNAL_DTYPE = td_utils.NVSHMEM_SIGNAL_DTYPE
    finalize_distributed = td_utils.finalize_distributed
    initialize_distributed = td_utils.initialize_distributed
    nvshmem_barrier_all_on_stream = td_utils.nvshmem_barrier_all_on_stream
    nvshmem_create_tensors = td_utils.nvshmem_create_tensors
    nvshmem_free_tensor_sync = td_utils.nvshmem_free_tensor_sync

    mod = pinned_t02_module(variant)

    m_per_rank = rows // ranks
    local_data = inputs['x'][rank]
    group = initialize_distributed()
    try:
        if (group.rank(), group.size()) != (rank, ranks):
            raise ValueError('runtime rank/world disagrees with the launcher')
        symm_ag_buffers = nvshmem_create_tensors((rows, cols), torch.float16, rank, ranks)
        symm_ag_buffer = symm_ag_buffers[rank]
        try:
            symm_signals = nvshmem_create_tensors((ranks,), NVSHMEM_SIGNAL_DTYPE, rank, ranks)
            symm_signal = symm_signals[rank]
            try:
                # Preserve sentinel outside the local slice so unwritten remote segments stay detectable.
                symm_ag_buffer.copy_(outputs['gathered'])
                symm_ag_buffer[rank * m_per_rank:(rank + 1) * m_per_rank, :].copy_(local_data)
                symm_signal.fill_(0)
                stream = torch.cuda.current_stream()
                if variant == 'cp_engine':
                    nvshmem_barrier_all_on_stream(stream)
                    mod.cp_engine_producer_all_gather_full_mesh_pull(
                        rank, ranks, local_data, symm_ag_buffers, stream, symm_signals
                    )
                    nvshmem_barrier_all_on_stream(stream)
                elif variant == 'original':
                    nvshmem_barrier_all_on_stream(stream)
                    mod.nvshmem_device_producer_all_gather_2d_put_block_kernel[(ranks,)](
                        symm_ag_buffer,
                        symm_signal,
                        m_per_rank * cols,
                        local_data.element_size(),
                        signal_target,
                        rank,
                        ranks,
                        ranks,
                    )
                    nvshmem_barrier_all_on_stream(stream)
                else:  # fixed
                    symm_signal[rank].fill_(signal_target)
                    nvshmem_barrier_all_on_stream(stream)
                    mod.nvshmem_device_producer_all_gather_2d_put_block_kernel[(ranks,)](
                        symm_ag_buffer,
                        symm_signal,
                        m_per_rank * cols,
                        local_data.element_size(),
                        signal_target,
                        rank,
                        ranks,
                        ranks - 1,
                    )
                    nvshmem_barrier_all_on_stream(stream)
                torch.cuda.synchronize()
                outputs['gathered'].copy_(symm_ag_buffer)
                outputs['signal'].copy_(symm_signal)
            finally:
                nvshmem_free_tensor_sync(symm_signal)
        finally:
            nvshmem_free_tensor_sync(symm_ag_buffer)
    finally:
        finalize_distributed()
