"""Verify the pinned T06 body, launch ABI, and the single host-side repair."""
import ast
from hashlib import sha256
from pathlib import Path
import re
import sys
from types import SimpleNamespace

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


def check_final_grids(functions):
    """Record the pinned final launches for two input nodes and a one-word output."""
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def record(*args, **meta):
                calls.append((grid(meta) if callable(grid) else grid, args, meta))
            return record

    wrappers = [functions[name] for name in ('ring_reduce', 'ring_reduce_tma', 'ring_reduce_non_tma')]
    env = dict(torch=SimpleNamespace(Tensor=object),
               triton=SimpleNamespace(set_allocator=lambda _: None, cdiv=lambda a, b: -(-a // b)),
               kernel_ring_reduce_tma=Kernel(), kernel_ring_reduce_non_tma=Kernel())
    exec(compile(ast.Module(body=wrappers, type_ignores=[]), 'pinned-ring-reduce', 'exec'), env)
    src, dst = SimpleNamespace(shape=(2, 1)), SimpleNamespace(shape=(1, 1))
    for tma in (True, False):
        env['has_tma'] = lambda: tma
        for node in (0, 1):
            calls.clear()
            result = env['ring_reduce'](src, dst, node, 2)
            if result is not dst or len(calls) != 1:
                raise ValueError('expected one final launch returning the supplied output')
            grid, args, meta = calls[0]
            if tma:
                if (grid != (1,) or args != (src, dst, 1, 1, node, 2)
                        or meta != dict(BLOCK_SIZE_M=256, BLOCK_SIZE_N=64, num_warps=4)):
                    raise ValueError('FullHost K13 expects one 256 by 64 tile')
            elif (grid != (16,) or args != (src, dst, 1, node, 2)
                  or meta != dict(BLOCK_SIZE=32768, num_warps=32)):
                raise ValueError('FullHost K14 expects sixteen CTAs with a one-word shard')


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

    check_final_grids(functions)
    for old, new in [('grid = lambda META: (triton.cdiv', 'grid = lambda META: (2 * triton.cdiv'),
                     ('16 if num_sms == -1', '1 if num_sms == -1')]:
        if pinned.count(old) != 1:
            raise ValueError(f'final grid control lost its anchor: {old}')
        changed = ast.parse(pinned.replace(old, new))
        try:
            check_final_grids({f.name: f for f in changed.body if isinstance(f, ast.FunctionDef)})
        except ValueError:
            continue
        raise ValueError(f'final grid change went undetected: {new}')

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
    print('T06 final source checks passed: actual dispatch, K13/K14 grids 1/16, both grid controls, complete K14 body/ABI and bound K13 body')


def check_fallback(host, common, regions):
    """Match the host allocation and dispatch, both K15 calls and both inlined K16 bodies."""
    functions = {f.name: f for f in ast.parse(host).body if isinstance(f, ast.FunctionDef)}
    create = functions['create_reduce_scater_2d_ctx']
    ctx, = [c for c in ast.walk(create) if isinstance(c, ast.Call) and ast.unparse(c.func) == 'ReduceScatter2DContext']
    if [ast.unparse(k.value) for k in ctx.keywords if k.arg == 'barrier'] != ['BarrierAllContext(True)']:
        raise ValueError('T06 lost its intra-node barrier context')
    calls = [ast.unparse(x) for x in ast.walk(functions['reduce_scatter_for_each_node'])
             if isinstance(x, ast.Call) and ast.unparse(x.func) == 'barrier_all_on_stream']
    if calls != ['barrier_all_on_stream(ctx.barrier, stream)']:
        raise ValueError('T06 scatter no longer submits its intra-node barrier on the bound stream')

    common_defs = {d.name: d for d in ast.parse(common).body}
    init, = [f for f in common_defs['BarrierAllContext'].body if isinstance(f, ast.FunctionDef) and f.name == '__init__']
    team, = [i for i in init.body if isinstance(i, ast.If) and ast.unparse(i.test) == 'self.is_intra_node']
    allocation = [ast.unparse(n) for n in team.body]
    if ([ast.unparse(n) for n in init.body[:2]] != ['self.is_intra_node = is_intra_node', 'self.target_value = 1']
            or 'self.rank = pynvshmem.my_pe()' not in allocation
            or 'self.local_rank = pynvshmem.team_my_pe(nvshmem.core.Teams.TEAM_NODE)' not in allocation
            or 'self.num_local_ranks = pynvshmem.team_n_pes(nvshmem.core.Teams.TEAM_NODE)' not in allocation
            or 'self.symm_barrier = nvshmem_create_tensor((self.num_local_ranks,), torch.int32)' not in allocation
            or 'self.symm_barrier.fill_(0)' not in allocation):
        raise ValueError('K15 initial target or the one-bank int32 host allocation changed')
    early, dispatch = common_defs['barrier_all_on_stream'].body[-2:]
    k15 = 'barrier_all_intra_node_non_atomic_block'
    if (ast.unparse(early.test) != 'ctx is None or not ctx.is_intra_node'
            or ast.unparse(early.body[0]) != 'return nvshmem_barrier_all_on_stream(stream)'
            or ast.unparse(dispatch.test) != 'supports_p2p_native_atomic()'
            or [ast.unparse(x) for x in dispatch.body] != [
                'barrier_all_intra_node_atomic_cas_block[1,](ctx.local_rank, ctx.rank, ctx.num_local_ranks, ctx.symm_barrier)']
            or [ast.unparse(x) for x in dispatch.orelse] != [
                f'{k15}[1,](ctx.local_rank, ctx.rank, ctx.num_local_ranks, ctx.symm_barrier, ctx.target_value)',
                'ctx.target_value += 1']):
        raise ValueError('K15 fallback dispatch, CTA grid or host target increment changed')

    k16 = '_barrier_all_intra_node_non_atomic_once_block'
    body = common_defs[k15].body
    if ast.unparse(body[1]) != 'tl.static_assert(symm_flags.dtype.element_ty == tl.int32 or symm_flags.dtype.element_ty == tl.int64)':
        raise ValueError('K15 flag type admission changed')
    pointers = ['symm_flags', 'symm_flags + num_ranks']
    if [ast.unparse(x) for x in body[2:]] != [
            f'{k16}(local_rank, rank, num_ranks, {ptr}, target_value)' for ptr in pointers]:
        raise ValueError('K15 no longer calls K16 once on each bank')
    def tree(statements):
        return ast.dump(ast.Module(body=statements, type_ignores=[]), include_attributes=False)

    # Strip the five argument bindings introduced by inlining, then compare the
    # entire SIMT region, including remote peer, store, wait and CTA join.
    definition = re.search(r'(?ms)^private def k15Body\b.*?^}', regions)
    if definition is None:
        raise ValueError('missing K15 inlined source definition')
    _, quoted = quotation(definition.group(), 'k15Body')
    regions_ = re.split(r'(?m)^  (?=with dl\.simt_exec_region)', quoted.strip('\n'))
    if len(regions_) != 3 or regions_[0]:
        raise ValueError('K15 quoted region count changed')
    expected = tree(common_defs[k16].body)
    for region, base in zip(regions_[1:], ['$((0 : Nat))', '$(numRanks)']):
        lines = region.strip().splitlines()
        if [line.strip() for line in lines[1:6]] != [
                'local_rank = $(localRank)', 'rank = $((rank : Int))', 'local_world_size = $(numRanks)',
                'symm_flags = flags + ' + base, 'target_value = $((target : Int))']:
            raise ValueError('K16 inlined host bindings changed')
        python = []
        for line in [lines[0], *lines[6:]]:
            if line.strip() == '}':
                continue
            if line.endswith(' {'):
                line = line[:-2] + ':'
            else:
                line = line.replace(' { pass }', ': pass')
            python.append(line)
        if tree(ast.parse('\n'.join(python)).body) != expected:
            raise ValueError('K16 full source differs from its inlined SIMT region')


def main():
    paths = [HERE / f'06-inter-node-reduce-scatter{suffix}.py' for suffix in ('', '-fixed')]
    original, fixed = [p.read_bytes().split(b'\n', 3)[3] for p in paths]
    if sha256(original).hexdigest() != '761b0bdc2cbdabe6befe0e30462e4ed1960b41b0cd8e8d6b3613fec76106673a':
        raise ValueError('original T06 does not match the pinned tutorial')
    old = b'signal_buf = signal_bufs[rank]'
    if original.count(old) != 1 or original.replace(old, b'signal_buf = signal_bufs[rank % local_world_size]') != fixed:
        raise ValueError('unexpected change outside the local signal selector')
    common = (HERE / 'common_ops_fallback.py').read_bytes().split(b'\n', 3)[3]
    if sha256(common).hexdigest() != '04aeb499b8e78014c1940515d97ac0d266666d42e3706a2714720397de306f58':
        raise ValueError('K15/K16 helper and host excerpts differ from pinned common_ops.py')
    regions = (ROOT / 'tests/lean/dist/TritonDistRegions.lean').read_text()
    for source in (original, fixed):
        check_fallback(source, common, regions)
        check_k12_submissions(source)
        check_native_rounds(source)
        if join_sites(source) != JOIN_SITES:
            raise ValueError('T06 dynamic stream join sites changed')
    print('T06 K15/K16 source checks passed: host allocation and dispatch, both bank offsets, complete inlined SIMT bodies')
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
