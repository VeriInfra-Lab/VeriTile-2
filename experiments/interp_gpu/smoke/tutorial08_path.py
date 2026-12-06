"""Per-rank harness of the batch `t08-path-001`: which reduce-scatter path tutorial 08 takes.

The owner's request (2026-12-05, decision list cq, item 2), as revised by the
owner's decision of 2026-12-06 (question 7, options (d) and (h1)): run tutorial
08 of Triton-distributed 7908e4ea through its own launcher `scripts/launch.sh`
on one node of 4 ranks (the main target), and on 2 logical nodes of 2 ranks;
print `with_pynvml()`, `has_fullmesh_nvlink()` and the path actually taken; and
check whether the ring path fails on the host when there are two nodes.

Nothing of the pinned checkout is edited, and the harness has not run on the
development host, which has no GPU. The tutorial file is found as
`tutorial01.py` finds tutorial 01, checked against its hash at the pin, and
executed whole as `__main__` (`runpy.run_path`), so its own program runs:
the runtime start, the 16384 x 12288 x 49152 GEMM, the torch reference, 20 + 100
calls of `gemm_rs_multi_node`, the `assert_close` check and the runtime stop
(T08:461-536). The launch as written on the six-GPU node is not run: from the
source it stops at RS:157 (`assert max_M % world_size == 0` with M = 16384 and
16384 % 6 = 4), before any reduce-scatter (T08 REPORT, "Launch as written on
six GPUs").

With `launch["nvshmem_symmetric_size"]`, the harness first writes that value
into `NVSHMEM_SYMMETRIC_SIZE` of its own process, before it imports
`triton_dist`; NVSHMEM reads it when the tutorial starts the runtime (T08:472). This
is the heap rerun of option (h1), not the tutorial as written: without it,
`scripts/launch.sh:136` sets 1000000000.

Before the tutorial runs, every rank prints the header line (environment,
`with_pynvml()`) and the library's own `has_fullmesh_nvlink()`: the
`lru_cache`d `nv_utils` function that RS imports (RS:41) and calls at RS:807.
Asking it early changes nothing later: its answer depends only on this
process's device count and the NVML or `nvidia-smi topo` matrix, and RS:807
reuses the cached value. So both values are recorded even when the tutorial
asserts. Then three names of the library module
`triton_dist.kernels.nvidia.reduce_scatter` (RS, hash-checked too) are wrapped
in this process only:

- `has_fullmesh_nvlink`, which `reduce_scatter_multi_node` asks (RS:807): the
  wrapper returns the library's answer. With
  `launch["force_ring"]` it then returns False, so RS:808 takes the ring path
  whatever the answer was.
- `reduce_scatter_for_each_node` (the full-mesh path: `cudaMemcpyAsync` to every
  peer, RS:573-579) and `reduce_scatter_for_each_node_ring` (the ring path,
  RS:493-550, which calls `reduce_scatter_ring_push_1d_intra_node_ce`, RS:243-281):
  the wrappers count the calls and print the first, with the RS context's
  `nnodes` and `local_world_size`. RS:806 passes `out_each_node = None` when
  `nnodes > 1`; the ring path then returns that `None` from RS:281 and calls
  `.data_ptr()` on it (RS:538-543) or copies from it (RS:530): the host failure
  the batch looks for.

Every value is printed as soon as it is known, on lines that start with
`t08-path rank <r>:`, so a failure or a hang still leaves it in stdout.log. When
the tutorial returns, the output `path` holds the same values:

    path  int32 [10]  RANK, WORLD_SIZE, LOCAL_WORLD_SIZE,
                      nnodes of the RS context at the first path call (-1: no call),
                      with_pynvml() (0 or 1),
                      has_fullmesh_nvlink() as the library answers it (0 or 1),
                      ring forced (0 or 1), full-mesh calls, ring calls,
                      GPUs that `nvidia-smi --list-gpus` lists (-1: no answer)

The last value is what `scripts/launch.sh:149` takes as `nproc_per_node`
without the argument. gpurun's launcher `triton-dist` always passes
`--nproc_per_node=<ranks>` (`scripts/gpurun/dist.py`), so no test of the batch
is the launch without arguments.
"""
from hashlib import sha256
import os
import runpy
import subprocess

TUTORIAL = '08-overlapping-gemm-reduce-scatter.py'
TUTORIAL_SHA256 = 'a15ec72d117d409cbd7f08c00604eecac8e17e047e80949eb0b48121d53334cb'
RS_SHA256 = '3704556b50fe5341945b02b1ff28735fdea13e15f08c53f45d647ae9b89ee423'
FULLMESH, RING = 'reduce_scatter_for_each_node', 'reduce_scatter_for_each_node_ring'


def checked(path, digest, what):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'installed {what} differs from Triton-distributed 7908e4ea')
    return path


def listed_gpus():
    try:
        return len(subprocess.run(['nvidia-smi', '--list-gpus'], capture_output=True, text=True,
                                  check=True).stdout.splitlines())
    except (OSError, subprocess.CalledProcessError):
        return -1


def run(rank, ranks, inputs, outputs, launch):
    if 'nvshmem_symmetric_size' in launch:  # NVSHMEM reads it when the tutorial starts it (T08:472)
        os.environ['NVSHMEM_SYMMETRIC_SIZE'] = str(int(launch['nvshmem_symmetric_size']))
    from pathlib import Path
    import torch
    from triton_dist import nv_utils
    import triton_dist.kernels.nvidia.reduce_scatter as rs
    from experiments.interp_gpu.internode_logical.harness import tutorial_file

    tutorial = checked(tutorial_file(TUTORIAL), TUTORIAL_SHA256, 'tutorial 08')
    checked(Path(rs.__file__), RS_SHA256, 'reduce_scatter.py')
    force = bool(launch.get('force_ring'))
    env = [int(os.environ[name]) for name in ('RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE')]
    state = {'nnodes': -1, 'pynvml': int(nv_utils.with_pynvml()), FULLMESH: 0, RING: 0, 'asked': False,
             'gpus': listed_gpus()}

    def say(text):
        print(f't08-path rank {rank}: {text}', flush=True)

    # launch.sh:149/151 prefer ARNOLD_WORKER_GPU/NUM over the GPU count and the default of one node;
    # launch.sh:136/139 keep NVSHMEM_SYMMETRIC_SIZE and NVSHMEM_DISABLE_CUDA_VMM when they are already set.
    say(f'RANK={env[0]} WORLD_SIZE={env[1]} LOCAL_WORLD_SIZE={env[2]} with_pynvml()={bool(state["pynvml"])} '
        f'nvidia-smi --list-gpus={state["gpus"]} force_ring={force} '
        + ' '.join(f'{name}={os.environ.get(name, "<unset>")}'
                   for name in ('ARNOLD_WORKER_GPU', 'ARNOLD_WORKER_NUM', 'CUDA_VISIBLE_DEVICES',
                                'NVSHMEM_SYMMETRIC_SIZE', 'NVSHMEM_DISABLE_CUDA_VMM')))
    state['fullmesh'] = int(nv_utils.has_fullmesh_nvlink())  # the cached answer RS:807 will reuse
    say(f'library has_fullmesh_nvlink()={bool(state["fullmesh"])}')

    library = rs.has_fullmesh_nvlink

    def has_fullmesh_nvlink():
        answer = library()
        if force and not state['asked']:
            say(f'RS:807 asks has_fullmesh_nvlink(): library {answer}, the harness returns False (ring forced)')
        state['asked'] = True
        return False if force else answer

    def counted(name):
        original = getattr(rs, name)

        def path(input, ctx, *rest, **kwargs):
            if not state[name]:
                state['nnodes'] = ctx.nnodes
                say(f'enters {name} ({"ring" if name == RING else "full-mesh copies"}): '
                    f'nnodes={ctx.nnodes} local_world_size={ctx.local_world_size} world_size={ctx.world_size}')
            state[name] += 1
            return original(input, ctx, *rest, **kwargs)
        return path

    # Module globals: reduce_scatter_multi_node looks these names up at every call (RS:807-810).
    rs.has_fullmesh_nvlink, rs.reduce_scatter_for_each_node, rs.reduce_scatter_for_each_node_ring = (
        has_fullmesh_nvlink, counted(FULLMESH), counted(RING))
    runpy.run_path(str(tutorial), run_name='__main__')  # the tutorial's own program, T08:461-536
    values = [*env, state['nnodes'], state['pynvml'], state['fullmesh'], int(force), state[FULLMESH], state[RING],
              state['gpus']]
    say(f'tutorial returned; full-mesh calls={state[FULLMESH]} ring calls={state[RING]}')
    outputs['path'].copy_(torch.tensor(values, dtype=torch.int32))
