"""Verify the pinned T06 body, launch ABI, and the single host-side repair."""
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.bench.check_body_corpus import jit_functions
from scripts.bench.jit_correspondence import check

NAME = 'kernel_inter_node_p2p_for_same_local_rank'
ABI = {'pointers': [['input', 'bf16'], ['output', 'bf16']],
       'scalars': [[key, 'integer'] for key in ('offset', 'local_world_size', 'M_per_rank', 'N')],
       'constexpr': []}


def main():
    paths = [HERE / f'06-inter-node-reduce-scatter{suffix}.py' for suffix in ('', '-fixed')]
    original, fixed = [p.read_bytes().split(b'\n', 3)[3] for p in paths]
    if sha256(original).hexdigest() != '761b0bdc2cbdabe6befe0e30462e4ed1960b41b0cd8e8d6b3613fec76106673a':
        raise ValueError('original T06 does not match the pinned tutorial')
    old = b'signal_buf = signal_bufs[rank]'
    if original.count(old) != 1 or original.replace(old, b'signal_buf = signal_bufs[rank % local_world_size]') != fixed:
        raise ValueError('unexpected change outside the local signal selector')
    lean = (HERE / 'Kernels.lean').read_text()
    for path in paths:
        if [f['function'] for f in jit_functions(path)] != [NAME]:
            raise ValueError('unexpected distributed kernel roster')
        result = check(path.read_text(), lean, NAME, NAME, 'signature', ABI)
        if result['status'] != 'PASS' or result['mode'] != 'pasted_body':
            raise ValueError(f'{path.name}: {result}')
        print(f"{path.name}: {result['statements']} statements, complete K12 body and launch ABI pass")


if __name__ == '__main__':
    main()
