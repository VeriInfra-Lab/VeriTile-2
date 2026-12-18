"""Launch the two-rank TileScale 71e71457 test on a single host."""
import os
import sys


def main(work):
    os.environ['TILELANG_USE_DISTRIBUTED'] = '1'
    os.environ.pop('TILELANG_USE_NVSHMEM', None)
    os.execv(sys.executable, [sys.executable, '-m', 'torch.distributed.run',
                              '--standalone', '--nproc-per-node=2', '--max-restarts=0',
                              '--module', 'gpurun', '_rank', work])


if __name__ == '__main__':
    main(sys.argv[1])
