"""Single-device receiver probe for #1936 at Triton-distributed 7908e4ea.

Only cp_from_recv_buf runs. The host grid, block formula and argument order
follow all_to_all_single_2d.py:186–204. WORLD_SIZE is the number of receive
slots, with two CTAs on one GPU. IS_INTRA_NODE=False removes the optional
barrier at lines 92–94. No transport or distributed process group is needed.
The extreme split is synthetic. The pinned test at lines 120–126 supplies
the int32 dtype, but its random generator does not produce this split.

The launch uses two distinct contiguous BF16 views. PID 0 starts at row 0
in both views. PID 1 has zero rows. An int32 product row * H at lines
108–112 can go negative at row 2^30 even in the control, independently
of trip-count arithmetic. Each backing allocation has 2^31 BF16 elements
before the logical pointer, plus a spare tile past the logical end.
This covers the signed negative offsets and the unwrapped nonnegative
indices of the mathematical copy. These pads keep either addressing
pattern inside allocated storage. They do not change kernel arithmetic.

The two backings total about 32 GiB at H=2, excluding the CUDA context,
compiler and allocator overhead. Only synchronized samples are returned.
The positive and negative probes have distinct tags. Inspect early rows
separately from the sign boundary, the tail, the first masked row and
their negative-offset counterparts. Samples do not establish a full copy.
"""

from hashlib import sha256
from importlib import import_module
from pathlib import Path


PIN = "a8fd95c2e19825c694aec4eed9a621b216f340f3e7d2d1418331e7d9c345b7c6"
WORLD_SIZE = 2
MAX_M = (1 << 31) - 1023
SENTINEL = -127


def check_source(path):
    """Refuse a different receiver module, including any edited helper."""
    digest = sha256(Path(path).read_bytes()).hexdigest()
    if digest != PIN:
        raise ValueError(f"D1 differs from Triton-distributed 7908e4ea: {digest}")


def tile_shape(hidden_dim):
    """Return (BLOCK_SIZE_M, BLOCK_SIZE) for a positive hidden dimension."""
    if hidden_dim < 1:
        raise ValueError("hidden_dim must be positive")
    block_size = 1 << (hidden_dim - 1).bit_length()
    return max(2048 // block_size, 1), block_size


def sample_rows(count, hidden_dim):
    """Signed row offsets from each logical pointer, in result order."""
    if hidden_dim != 2 or count not in (MAX_M - 1, MAX_M):
        raise ValueError("expected the H=2 control or candidate")
    height, _ = tile_shape(hidden_dim)
    sign = (1 << 31) // hidden_dim
    return (0, height - 1, height, sign - 1, sign, count - 1, count,
            -sign, -sign + height - 1, count - 1 - 2 * sign, count - 2 * sign, -1)


def run(inputs, outputs, launch):
    """Return raw BF16 samples. Allocation, compilation and execution errors propagate."""
    import torch

    count, hidden_dim = launch["count"], launch["hidden_dim"]
    rows = sample_rows(count, hidden_dim)
    device = outputs["after"].device
    # Import triton_dist first so that it can register its Triton plugin.
    module = import_module("triton_dist.kernels.nvidia.all_to_all_single_2d")
    check_source(module.__file__)
    block_m, block = tile_shape(hidden_dim)
    pad = (1 << 31) // hidden_dim
    print(f"D1 allocate: H={hidden_dim} count={count} MAX_M={MAX_M} tile={block_m}x{block}", flush=True)
    recv = torch.full((pad + WORLD_SIZE * MAX_M + block_m, hidden_dim), 37,
                      dtype=torch.bfloat16, device=device)
    out = torch.full((pad + count + block_m, hidden_dim), SENTINEL,
                     dtype=torch.bfloat16, device=device)
    splits = torch.tensor([count, 0], dtype=torch.int32, device=device)
    sync = torch.zeros((WORLD_SIZE, WORLD_SIZE), dtype=torch.int32, device=device)
    # Give each sample its own exact BF16 values, including both padding regions.
    for j, row in enumerate(rows):
        recv[pad + row, 0] = 2 * j + 1
        recv[pad + row, 1] = 2 * j + 2

    def samples(backing):
        return torch.stack([backing[pad + row] for row in rows])

    outputs["rows"].copy_(torch.tensor(rows, dtype=torch.int64, device=device))
    outputs["splits"].copy_(splits)
    outputs["source"].copy_(samples(recv))
    outputs["before"].copy_(samples(out))
    torch.cuda.synchronize(device)
    print("D1 launch: receiver only, grid=(2,), num_warps=32", flush=True)
    module.cp_from_recv_buf[(WORLD_SIZE,)](
        0, 0, WORLD_SIZE, sync,
        output_ptr=out[pad:pad + count],
        recv_buf_ptr=recv[pad:pad + WORLD_SIZE * MAX_M],
        output_split_ptr=splits,
        WORLD_SIZE=WORLD_SIZE, MAX_M=MAX_M, HIDDEN_DIM=hidden_dim,
        BLOCK_SIZE_M=block_m, BLOCK_SIZE=block,
        IS_INTRA_NODE=False, num_warps=32,
    )
    torch.cuda.synchronize(device)
    print("D1 synchronized: collecting output samples", flush=True)
    outputs["after"].copy_(samples(out))
    torch.cuda.synchronize(device)
