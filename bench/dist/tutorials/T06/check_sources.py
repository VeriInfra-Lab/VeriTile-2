"""Verify the pinned T06 body, launch ABI, and the single host-side repair."""
import ast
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


def join_sites(source):
    """Host joins in source order, including the loop around the repeated cut."""
    join_rows = []
    for function in ast.parse(source).body:
        if not isinstance(function, ast.FunctionDef):
            continue
        loops = [n for n in ast.walk(function) if isinstance(n, ast.For)]
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'wait_stream':
                containers = tuple((ast.unparse(loop.target), ast.unparse(loop.iter)) for loop in loops
                                   if any(child is node for child in ast.walk(loop)))
                join_rows.append((node.lineno, function.name, ast.unparse(node), containers))
    return sorted(join_rows)


JOIN_SITES = [
    (346, 'reduce_scatter_for_each_node', 'reduction_stream.wait_stream(stream)', (('n', 'range(0, nnodes)'),)),
    (376, 'reduce_scatter_for_each_node', 'stream.wait_stream(reduction_stream)', ()),
    (390, 'reduce_scatter_multi_node', 'ctx.p2p_stream.wait_stream(stream)', ()),
    (424, 'reduce_scatter_2d_op', 'reduction_stream.wait_stream(current_stream)', ()),
]


def main():
    paths = [HERE / f'06-inter-node-reduce-scatter{suffix}.py' for suffix in ('', '-fixed')]
    original, fixed = [p.read_bytes().split(b'\n', 3)[3] for p in paths]
    if sha256(original).hexdigest() != '761b0bdc2cbdabe6befe0e30462e4ed1960b41b0cd8e8d6b3613fec76106673a':
        raise ValueError('original T06 does not match the pinned tutorial')
    old = b'signal_buf = signal_bufs[rank]'
    if original.count(old) != 1 or original.replace(old, b'signal_buf = signal_bufs[rank % local_world_size]') != fixed:
        raise ValueError('unexpected change outside the local signal selector')
    for source in (original, fixed):
        if join_sites(source) != JOIN_SITES:
            raise ValueError('T06 dynamic stream join sites changed')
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
