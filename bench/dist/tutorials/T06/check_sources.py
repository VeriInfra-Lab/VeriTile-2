"""Verify the pinned T06 body, launch ABI, and the single host-side repair."""
import ast
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from scripts.bench.check_body_corpus import jit_functions
from scripts.bench.jit_correspondence import check, quotation
from textwrap import dedent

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


def check_k12_submissions(source):
    """Check which iterations launch K12 and which CTA owns each submission."""
    module = ast.parse(source)
    functions = {f.name: f for f in module.body if isinstance(f, ast.FunctionDef)}
    create = functions['create_reduce_scater_2d_ctx']
    submit = functions['reduce_scatter_for_each_node']

    def assignments(tree, name):
        return [ast.unparse(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]

    if assignments(create, 'num_p2p_sms') != ['1']:
        raise ValueError('K12 does not have exactly one issuing CTA per host rank')
    context, = [n for n in ast.walk(create) if isinstance(n, ast.Call)
                and ast.unparse(n.func) == 'ReduceScatter2DContext']
    if [ast.unparse(k.value) for k in context.keywords if k.arg == 'num_p2p_sms'] != ['num_p2p_sms']:
        raise ValueError('K12 launch width does not use the checked context field')

    def k12_calls(tree):
        return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Subscript) and ast.unparse(n.func.value) == NAME]

    launch, = k12_calls(submit)
    loop, = [n for n in ast.walk(submit) if isinstance(n, ast.For) and launch in ast.walk(n)]
    if (ast.unparse(loop.target), ast.unparse(loop.iter)) != ('n', 'range(0, nnodes)'):
        raise ValueError('K12 submission loop no longer enumerates the nodes')
    guard, split = [n for n in ast.walk(loop) if isinstance(n, ast.If) and launch in ast.walk(n)]
    if (ast.unparse(guard.test), ast.unparse(split.test)) != ('nnodes > 1', 'n == nnodes - 1'):
        raise ValueError('K12 nonlocal/local condition changed')
    if len(split.body) != 1 or not isinstance(split.body[0], ast.Expr) or not isinstance(
            split.body[0].value.func, ast.Attribute) or split.body[0].value.func.attr != 'copy_':
        raise ValueError('the last K12 iteration must use the local copy')
    if (len(split.orelse) != 2 or assignments(split.orelse[0], 'grid') != ['lambda META: (ctx.num_p2p_sms,)']
            or not isinstance(split.orelse[1], ast.Expr) or split.orelse[1].value is not launch
            or ast.unparse(launch.func.slice) != 'grid' or ast.unparse(launch.args[0]) != 'n'):
        raise ValueError('the nonlocal iteration must launch K12 once with this grid and offset')


def check_native_rounds(source):
    """Every target-node iteration uses the same context and current stream."""
    tree = ast.parse(source)
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    context = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == 'ReduceScatter2DContext')
    reset = next(f for f in context.body if isinstance(f, ast.FunctionDef) and f.name == 'reset_barriers')
    if [ast.unparse(s) for s in reset.body] != ['self.symm_signal_bufs[self.local_rank].fill_(0)']:
        raise ValueError('T06 reset no longer leaves the separate native barrier flags untouched')
    host = functions['reduce_scatter_for_each_node']
    loop, = [s for s in ast.walk(host) if isinstance(s, ast.For)]
    stream, = [s for s in host.body if isinstance(s, ast.With) and loop in s.body]
    if (ast.unparse(stream.items[0].context_expr), ast.unparse(loop.target), ast.unparse(loop.iter)) != (
            'torch.cuda.stream(stream)', 'n', 'range(0, nnodes)'):
        raise ValueError('T06 native rounds no longer enumerate target nodes on the same stream')
    calls = [ast.unparse(s.value) for s in loop.body if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)]
    if calls.count('barrier_all_on_stream(ctx.barrier, stream)') != 1:
        raise ValueError('T06 must call the same context barrier directly on every loop iteration')
    barrier_refs = [node for node in ast.walk(loop) if isinstance(node, ast.Attribute) and ast.unparse(node) == 'ctx.barrier']
    if len(barrier_refs) != 1:
        raise ValueError('the target-node loop may use ctx.barrier only at the native barrier call')
    if any(isinstance(s, (ast.Continue, ast.Break, ast.Return)) for s in ast.walk(loop)):
        raise ValueError('the T06 loop can bypass a native barrier iteration')


def check_final_read(pinned, tutorial, final_lean, t05_lean):
    """Link the final call to both pinned bodies and the descriptor specialization."""
    payload = pinned.split('\n', 3)[3]
    if sha256(payload.encode()).hexdigest() != '679d3ccaf2f0069612a29fb9d820e41ee9688d5edceab843374e329835bc277b':
        raise ValueError('RS:638-790 differs from blob 6be4e4e8c878c597b965203f2e688a22410e3de3')
    functions = {f.name: f for f in ast.parse(pinned).body if isinstance(f, ast.FunctionDef)}
    caller, = [f for f in ast.parse(tutorial).body
               if isinstance(f, ast.FunctionDef) and f.name == 'reduce_scatter_multi_node']
    calls = [ast.unparse(n) for n in ast.walk(caller) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == 'ring_reduce']
    if calls != ['ring_reduce(rs_resutl_per_node, output, ctx.node_id, ctx.nnodes)']:
        raise ValueError('T06 no longer reads the two node partials through ring_reduce')
    route = functions['ring_reduce'].body[-1]
    if (ast.unparse(route.test) != 'has_tma()'
            or ast.unparse(route.body[0].value.func) != 'ring_reduce_tma'
            or ast.unparse(route.orelse[0].value.func) != 'ring_reduce_non_tma'):
        raise ValueError('T06 final TMA dispatch changed')

    name = 'kernel_ring_reduce_non_tma'
    abi = dict(pointers=[['in_ptr','bf16'], ['out_ptr','bf16']],
               scalars=[['elems_per_rank','integer'], ['begin_idx','integer']],
               constexpr=['NUM_SPLITS', 'BLOCK_SIZE'])
    result = check(pinned, final_lean, name, name, 'nonTmaSignature', abi)
    if result['status'] != 'PASS' or result['mode'] != 'pasted_body':
        raise ValueError(f'K14 full source/ABI: {result}')

    header, body = quotation(t05_lean, 'ringAt', raw_python=True)
    for key, expr in [('M_total','M_per_rank * num_splits'), ('FIRST','(begin_idx + 1) % num_splits')]:
        if f'let {key} := {expr}\n' not in header or body.count(key) != 1:
            raise ValueError(f'K13 parameter binding changed: {key}')
        body = body.replace(key, f'({expr})')
    compiled = ast.parse(dedent(body)).body[1:]  # ringAt carries T05's descriptive docstring
    source = functions['kernel_ring_reduce_tma'].body
    if [ast.dump(n) for n in compiled] != [ast.dump(n) for n in source]:
        raise ValueError('bound K13 body differs from the fixed source')
    print('T06 final source checks passed: actual dispatch, complete K14 body/ABI and bound K13 body')


def main():
    paths = [HERE / f'06-inter-node-reduce-scatter{suffix}.py' for suffix in ('', '-fixed')]
    original, fixed = [p.read_bytes().split(b'\n', 3)[3] for p in paths]
    if sha256(original).hexdigest() != '761b0bdc2cbdabe6befe0e30462e4ed1960b41b0cd8e8d6b3613fec76106673a':
        raise ValueError('original T06 does not match the pinned tutorial')
    old = b'signal_buf = signal_bufs[rank]'
    if original.count(old) != 1 or original.replace(old, b'signal_buf = signal_bufs[rank % local_world_size]') != fixed:
        raise ValueError('unexpected change outside the local signal selector')
    for source in (original, fixed):
        check_k12_submissions(source)
        check_native_rounds(source)
        if join_sites(source) != JOIN_SITES:
            raise ValueError('T06 dynamic stream join sites changed')
    check_final_read((HERE / 'reduce_scatter_final.py').read_text(), fixed,
                     (HERE / 'FinalRead.lean').read_text(), (HERE.parent / 'T05/Kernels.lean').read_text())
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
