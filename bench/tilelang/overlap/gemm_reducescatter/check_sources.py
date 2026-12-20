"""Compare all three TileScale factory ASTs against K-S.1 T4–T6."""
import argparse
import ast
import hashlib
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
READER = runpy.run_path(str(HERE.parents[1] / 'moe/all_to_all_single_2d/check_sources.py'))
# File, pinned Git blob, factory, normalized AST SHA-256
FACTORIES = {
    'overlapped': ('example_gemm_rs_overlapped.py', '0094e2ec0782ee83f08b6e72921c3dfef0ce0cd5',
                   'gemm_kernel', 'be2a86f1b45d1d37642e0b24e98d6e22297c82d0f73155e5986a835aabeb3494'),
    'specialized': ('example_gemm_rs_specialized.py', '51c0dad09572c4b39fab3404e1571ca4f9976384',
                    'gemm_rs_specialized_kernel', 'ab03161cc0b7809908fb6768fc85795da056ef128e73241dd119993d3e027dae'),
    'ring': ('reduce_scatter_utils.py', 'df941fff61b43d21477122b03a323bb5e10ff2aa',
             'kernel_ring_reduce_tma', '5653dda69c9bec9bd9518aced053e95338767946f347ab3f69a495659e45fb0a'),
}


def fingerprint(tree):
    # Skip optional empty fields (e.g. type_params introduced in Python 3.12).
    def key(x):
        if isinstance(x, ast.AST):
            return type(x).__name__, [(k, key(v)) for k, v in ast.iter_fields(x)
                                      if v is not None and v != []]
        if isinstance(x, list):
            return [key(v) for v in x]
        return x
    return hashlib.sha256(repr(key(tree)).encode()).hexdigest()


def pinned(path, blob, name):
    data = path.read_bytes()
    if hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() != blob:
        raise ValueError(f'{path.name}: wrong source blob')
    fn = READER['extract_function'](ast.parse(data), name)
    fn.decorator_list = []  # compile_once is a host JIT option
    for arg in fn.args.args:
        arg.annotation = None
    for helper in fn.body:
        if isinstance(helper, ast.FunctionDef) and helper.name in ('tile_coords', 'swizzle_2d'):
            helper.decorator_list = [ast.parse('T.macro', mode='eval').body]
        if isinstance(helper, ast.FunctionDef) and isinstance(helper.body[-1], ast.Return):
            pair = helper.body[-1].value
            if isinstance(pair, ast.Tuple):
                helper.body[-1:] = [ast.Assign([ast.Name('coords', ast.Store())], pair),
                                    ast.Return(ast.Name('coords', ast.Load()))]
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and ast.unparse(node.func) in ('driver.get_num_sms', 'T.atom_add'):
            node.func = ast.Name(id=node.func.attr, ctx=ast.Load())
    return fingerprint(fn)


def check(text, sources=None):
    for definition, (file, blob, name, digest) in FACTORIES.items():
        if sources and pinned(sources / file, blob, name) != digest:
            raise ValueError(f'{name}: pinned factory changed')
        body = READER['extract_tilescale_block'](text, definition)
        python = READER['tilescale_suite_to_python'](body.replace('} else:', '}; else:'))
        factory, = ast.parse(python).body
        if fingerprint(factory) != digest:
            raise ValueError(f'{name}: quotation mismatch')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', type=Path, help='pinned examples/distributed/gemm_reducescatter directory')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    source = (HERE / 'Kernels.lean').read_text()
    check(source, args.sources)
    if args.self_test:
        for old, new in [('sem="release"', 'sem="relaxed"'), ('tma_wait_complete=True', 'tma_wait_complete=False'),
                         ('dst_pe=dst_rank', 'dst_pe=local_rank'), ('begin_idx + 1', 'begin_idx + 0')]:
            try:
                check(source.replace(old, new, 1))
            except ValueError:
                continue
            raise AssertionError(f'missed mutation: {old}')
    print('T4, T5 and T6 quotations match the pinned factory fingerprints.')
