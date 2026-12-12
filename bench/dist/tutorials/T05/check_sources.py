"""Check both pinned T05 kernels, their host specialization, the host copies and K10 launch, and the allocation repair."""
import ast
from contextlib import contextmanager
from hashlib import sha256
from inspect import cleandoc
from pathlib import Path
import re
import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace
from typing import List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from scripts.bench.jit_correspondence import check, quotation

K10 = 'kernel_ring_reduce'
K11 = 'barrier_all_intra_node_atomic_cas_block'
ABI10 = dict(pointers=[['c_ptr', 'bf16'], ['out_ptr', 'bf16']],
             scalars=[[n, 'integer'] for n in ('M_per_rank', 'N', 'begin_idx')],
             constexpr=['num_splits', 'BLOCK_SIZE_M', 'BLOCK_SIZE_N'])
ABI11 = dict(pointers=[['symm_flag_ptr', 'i32']],
             scalars=[[n, 'integer'] for n in ('local_rank', 'rank', 'local_world_size')], constexpr=[])


def function(source, name):
    return next(f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == name)


def tree(nodes):
    return ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)


def check_compiled_sources(lean, k10, k11):
    header, body = quotation(lean, 'ringAt', raw_python=True)
    for name, expr in [('M_total', 'M_per_rank * num_splits'), ('FIRST', '(begin_idx + 1) % num_splits')]:
        if f'let {name} := {expr}\n' not in header or body.count(name) != 1:
            raise ValueError(f'K10 host binding changed: {name}')
        body = body.replace(name, f'({expr})')
    impl = ast.parse(dedent(body)).body
    if (cleandoc(impl[0].value.value) != cleandoc(k10.body[0].value.value) or
            tree(impl[1:]) != tree(k10.body[1:])):
        raise ValueError('K10 specialization differs from the pinned loop, descriptor or arithmetic')

    _, region = quotation(lean, 'barrierAt')
    lines = [line.strip() for line in region.splitlines() if line.strip()]
    if lines[1:4] != ['local_rank = $(localRank)', 'rank = $((rank : Int))', 'local_world_size = $(ranks)']:
        raise ValueError('K11 host bindings changed')
    rows, depth = [], 0
    for line in lines[:1] + lines[4:]:
        if line == '}':
            depth -= 1
        elif line.endswith('{'):
            rows.append('    ' * depth + line[:-1].rstrip() + ':')
            depth += 1
        else:
            rows.append('    ' * depth + line.replace(' { pass }', ': pass'))
    if depth != 0 or tree(ast.parse('\n'.join(rows)).body) != tree(k11.body[1:]):
        raise ValueError('K11 specialization differs from the pinned SIMT, CAS or CTA barrier')


def check_k11_roster(helper):
    """Connect the NVIDIA helper's AOT launch geometry to the checked Lean roster."""
    k11 = function(helper, K11)
    aot, = [d for d in k11.decorator_list if isinstance(d, ast.Call) and
            isinstance(d.func, ast.Name) and d.func.id == 'aot_compile_spaces']
    spec = ast.literal_eval(aot.args[0])[K11 + '_i32']
    if spec['grid'] != ['1', '1', '1']:
        raise ValueError('K11 AOT grid differs from the single CTA launched by the host')
    algo, = spec['triton_algo_infos']
    warps = algo['num_warps']
    if type(warps) is not int or warps <= 0:
        raise ValueError('K11 AOT num_warps must be a positive integer')
    # NVIDIA CUDA C++ Programming Guide 12.8, §4.2 (Hardware Multithreading):
    # https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#hardware-multithreading
    threads = warps * 32
    client = f"""import bench.dist.tutorials.T05.Proofs.RankedBarrier
open VeriTile.Bench.T05 VeriTile.Bench.T05.RankedBarrier
example (n r t : Nat) : (sourceArgs n r t).threadCount = {threads} := rfl
example (n : Nat) (r : Fin n) :
  (barrierAt "flag" r r n).checkedThreadArgs
    {{ sourceArgs n r 0 with agent := .cta ⟨r,[0]⟩, wholeCta := Bool.true }} {threads} =
    .ok ((List.range {threads}).map (sourceArgs n r)) := checkedRoster n r
"""
    subprocess.run(['lake', 'env', 'lean', '--stdin'], input=client, text=True,
                   cwd=HERE.parents[3], check=True)
    return threads


class Log(list):
    stream = None  # the stream selected by `with torch.cuda.stream(...)`; None outside it


class Rows:
    """Row-major 2-D view of one rank's region: rows [first, first + rows) of `cols` columns."""
    def __init__(self, log, region, rank, rows, cols, first=0, dtype=None):
        self.log, self.region, self.rank, self.rows, self.cols, self.first = log, region, rank, rows, cols, first
        self.dtype, self.device = dtype, 'unit-test'

    @property
    def shape(self):
        return (self.rows, self.cols)

    def __getitem__(self, key):
        rows, cols = key
        if cols != slice(None) or rows.step is not None or not 0 <= rows.start <= rows.stop <= self.rows:
            raise ValueError(f'unexpected view {key} of {self.region}')
        return Rows(self.log, self.region, self.rank, rows.stop - rows.start, self.cols, self.first + rows.start)

    def copy_(self, other):
        if self.shape != other.shape:
            raise ValueError('copy_ between different shapes')
        self.log.append(('copy', self, other, self.log.stream))

    def cells(self):
        return [(self.rank, self.region, (self.first + i) * self.cols + j)
                for i in range(self.rows) for j in range(self.cols)]


class Kernel:
    def __init__(self, log):
        self.log = log

    def __getitem__(self, grid):
        return lambda *args, **kw: self.log.append(('launch', grid, args, kw, self.log.stream))


HOST = ['reduce_scatter_intra_node', 'intra_node_scatter', 'ring_reduce']


def load_host(source, log, rank):
    """Execute the three pinned host functions; stub torch, triton, K10 and K11, and record each call."""
    @contextmanager
    def on(stream):
        old, log.stream = log.stream, stream
        try:
            yield
        finally:
            log.stream = old
    def empty(shape, **kw):
        log.append(('allocate', shape, kw['dtype']))
        return Rows(log, 'output', rank, *shape)
    env = dict(requires_p2p_native_atomic=lambda f: f, List=List, Optional=Optional,
               torch=SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda: log.base, stream=on),
                                     empty=empty, Tensor=object),
               triton=SimpleNamespace(cdiv=lambda a, b: -(-a // b), set_allocator=lambda f: log.append(('allocator',))),
               kernel_ring_reduce=Kernel(log),
               barrier_all_intra_node_atomic_cas_block={(1,): lambda *args: log.append(('barrier', args))})
    exec(compile(ast.Module(body=[function(source, n) for n in HOST], type_ignores=[]), 'T05-pinned-host', 'exec'), env)
    for name in HOST[1:]:  # record the call, then run the pinned body
        env[name] = (lambda real, tag: lambda *args: (log.append((tag, args)), real(*args))[1])(
            env[name], name.split('_')[-1])
    return env


def run_host(source, dtype, n=2, rows=3, cols=8, rank=1):
    """Run the pinned host on one rank; return its copies (cell lists), its K10 launch and its output."""
    log = Log()
    log.base = object()
    env = load_host(source, log, rank)
    inp = Rows(log, 'input', rank, n * rows, cols, dtype=dtype)
    bufs = [Rows(log, 'scatter', q, n * rows, cols) for q in range(n)]
    flag = object()
    output = env['reduce_scatter_intra_node'](inp, bufs, flag, rank, n)
    kinds = [entry[0] for entry in log]
    if kinds != ['allocate', 'scatter'] + ['copy'] * n + ['barrier', 'reduce', 'allocator', 'launch']:
        raise ValueError(f'T05 host call sequence changed: {kinds}')
    if (log[:2] != [('allocate', (rows, cols), dtype), ('scatter', (inp, bufs, rank, log.base))] or
            log[2 + n:4 + n] != [('barrier', (rank, rank, n, flag)), ('reduce', (bufs[rank], output, rank, n, log.base))]):
        raise ValueError('T05 host call arguments changed')
    copies = log[2:2 + n]
    if any(entry[3] is not log.base for entry in copies) or log[-1][4] is not log.base:
        raise ValueError('a T05 copy or the K10 launch left the current stream')
    return [(d.cells(), s.cells()) for _, d, s, _ in copies], log[-1], output


def lean_launch(kernels, segment):
    """`ringAt`'s parameter names and the arguments `statements` passes to it."""
    params = re.findall(r'^def ringAt \(c_ptr out_ptr : RegionName\) \(([\w ]+) : Nat\) : ComputeKernel :=$',
                        kernels, re.M)
    calls = re.findall(r'^  let \.mk _ _ code := ringAt (.*)$', segment, re.M)
    if len(params) != 1 or len(calls) != 1:
        raise ValueError('ringAt signature or statements call changed')
    return ['c_ptr', 'out_ptr'] + params[0].split(), calls[0].split()


# Every rank's copies in HOSTS are compared cell by cell; GRIDS add tile-boundary shapes for the K10 launch.
HOSTS = [(2, 3, 2), (3, 2, 3), (4, 1, 2)]
GRIDS = [(2, 256, 64), (2, 257, 65), (3, 300, 130)]


CAPPED = [(rows, cols, sms) for rows, cols in [(256, 128), (256, 256), (257, 129), (512, 385)]
          for tiles in [((rows + 255) // 256) * ((cols + 127) // 128)]
          for sms in sorted({1, 3, tiles, tiles + 1})]


def lean_host_model():
    """Evaluate the Lean host copies (`hostCopy_at`: scatterSlot ← inputSlot) and both K10 grids."""
    copies = ', '.join(f'model {n} {r} {c} {src}' for n, r, c in HOSTS for src in range(n))
    tiles = ', '.join(f'Whole.tiles {r} {c}' for _, r, c in HOSTS + GRIDS)
    capped = ', '.join(f'grid ⟨2, {r}, {c}, {sms}⟩' for r, c, sms in CAPPED)
    client = f"""import tests.lean.dist.Tutorial05Whole
import bench.dist.tutorials.T05.Proofs.CappedGrid
open VeriTile.Bench.T05.Capped.Persistent
open VeriTile.Dist VeriTile.Tests.T05Pilot
def rankOf (a : Addr) : Int := match a.space with | .global r => r | _ => -1
def regionOf (a : Addr) : String :=
  if a.region = "scatter" then "scatter" else if a.region = "input" then "input" else "other"
def model (n rows cols src : Nat) : List ((Int × String × Nat) × (Int × String × Nat)) :=
  if h : src < n then
    (List.finRange n).flatMap fun peer => (List.finRange rows).flatMap fun i => (List.finRange cols).map fun j =>
      let d := scatterSlot peer ⟨src, h⟩ i j
      let s := inputSlot ⟨src, h⟩ peer i j
      ((rankOf d, regionOf d, d.offset), (rankOf s, regionOf s, s.offset))
  else []
#eval ([{copies}], [{tiles}], [{capped}])
"""
    out = subprocess.run(['lake', 'env', 'lean', '--stdin'], input=client, text=True, capture_output=True,
                         cwd=HERE.parents[3], check=True).stdout
    copies, tiles, grids = ast.literal_eval(out)
    return copies, dict(zip([(r, c) for _, r, c in HOSTS + GRIDS], tiles)), dict(zip(CAPPED, grids, strict=True))


def check_host_calls(source, model, launch):
    """Compare intra_node_scatter's copies and ring_reduce's K10 launch with the Lean launch model."""
    copies, tiles = iter(model[0]), model[1]
    names = [a.arg for a in function(source, K10).args.args]
    for n, rows, cols in HOSTS + GRIDS:
        for rank in range(n):
            done, (_, grid, args, kw, _), output = run_host(source, object(), n, rows, cols, rank)
            # Lean prints each ((rank, region, offset), (rank, region, offset)) pair as ((r, g, o), r, g, o).
            if (n, rows, cols) in HOSTS and sorted((*d, *s) for ds, ss in done for d, s in zip(ds, ss)) != sorted(
                    (*e[0], *e[1:]) for e in next(copies)):
                raise ValueError(f'T05:192–200 copies differ from hostCopySeg at {(n, rows, cols, rank)}')
            if len(args) > len(names) or set(kw) - {'num_warps'} - set(names[len(args):]):
                raise ValueError('K10 launch passes unexpected arguments')
            if kw.get('num_warps') != 4:
                raise ValueError('default K10 launch must use four warps')
            meta = dict(zip(names, args)) | kw
            if grid(meta) != (tiles[rows, cols],):
                raise ValueError(f'K10 grid {grid(meta)} differs from Whole.tiles {rows} {cols}')
            env = {'"scatter"': 'scatter', '"output"': 'output', 'rows': rows, 'cols': cols, 'rank': rank, 'n': n}
            for name, arg in zip(*launch):
                value = meta[name]
                if isinstance(value, Rows):
                    if (value.rank, value.first) != (rank, 0) or name == 'out_ptr' and value is not output:
                        raise ValueError(f'K10 {name} is not the rank-local base of its region')
                    value = value.region
                if value != (env[arg] if arg in env else int(arg)):
                    raise ValueError(f'K10 argument {name} = {value} differs from ringAt {arg}')
    if next(copies, None) is not None:
        raise ValueError('unused Lean host copies')


def check_capped_calls(source, grids, launch):
    """Compare capped host calls to the reflected CTA and computed Lean grid."""
    params, args_lean = launch
    if args_lean != ['"scatter"', '"output"', 'rows', 'cols', 'rank', 'n', '256', '128']:
        raise ValueError('unexpected capped ringAt arguments in CappedGridRun.statements')
    for (rows, cols, sms), expected in grids.items():
        log = Log()
        stream = object()
        env = load_host(source, log, 1)
        inp = Rows(log, 'scatter', 1, 2 * rows, cols)
        out = Rows(log, 'output', 1, rows, cols)
        returned = env['ring_reduce'](inp, out, 1, 2, stream, sms)
        if returned is not out or [e[0] for e in log] != ['reduce', 'allocator', 'launch']:
            raise ValueError('capped K10 must launch once and return its output')
        _, grid, args, meta, current = log[-1]
        if args != (inp, out, rows, cols, 1, 2) or current is not stream:
            raise ValueError('capped K10 argument or stream mismatch')
        if meta != {**dict(zip(params[6:], map(int, args_lean[6:]), strict=True)), 'num_warps': 8}:
            raise ValueError('capped K10 requires a 256 by 128 tile and eight warps')
        if grid(meta) != (expected,):
            raise ValueError(f'capped K10 grid differs from Persistent.grid for {(rows, cols, sms)}')


def check_divisibility(source):
    """ring_reduce's assert (T05:135) rejects every shape outside the model: M = n·rows rows, rows output rows."""
    for n, total, out in [(2, 7, 3), (3, 7, 2), (2, 6, 4), (2, 6, 2)]:
        log = Log()
        try:
            load_host(source, log, 0)['ring_reduce'](
                Rows(log, 'scatter', 0, total, 4), Rows(log, 'output', 0, out, 4), 0, n, object())
        except AssertionError:
            continue
        raise ValueError(f'ring_reduce accepted {total} rows for {n} ranks into {out} output rows')


# Each rewrites the pinned host once; check_host_calls or check_divisibility must reject it.
MUTATIONS = [
    ('default warps', 'num_warps=4,', 'num_warps=8,'),
    ('capped warps', 'num_warps=8,', 'num_warps=4,'),
    ('capped width', 'BLOCK_SIZE_N=128,', 'BLOCK_SIZE_N=64,'),
    ('capped height', 'BLOCK_SIZE_M=256,\n                BLOCK_SIZE_N=128,',
     'BLOCK_SIZE_M=128,\n                BLOCK_SIZE_N=128,'),
    ('capped grid', 'min(\n            triton.cdiv', 'max(\n            triton.cdiv'),
    ('destination rank', 'scatter_bufs_intra_node[remote_local_rank][', 'scatter_bufs_intra_node[local_rank]['),
    ('destination row slice', 'local_rank * M_per_rank:(local_rank + 1) * M_per_rank, :]',
     'remote_local_rank * M_per_rank:(remote_local_rank + 1) * M_per_rank, :]'),
    ('source row slice', 'input_intra_node[remote_local_rank *\n' + ' ' * 41 + 'M_per_rank:(remote_local_rank + 1) *',
     'input_intra_node[local_rank *\n' + ' ' * 41 + 'M_per_rank:(local_rank + 1) *'),
    ('peer rotation', '(local_rank + i + 1) % local_world_size', '(local_rank + 1) % local_world_size'),
    ('grid expression', 'triton.cdiv(N, META["BLOCK_SIZE_N"]), )', 'triton.cdiv(N, META["BLOCK_SIZE_M"]), )'),
    ('launch argument order', 'begin_idx,\n                num_splits,\n                BLOCK_SIZE_M=256,\n                BLOCK_SIZE_N=64,',
     'num_splits,\n                begin_idx,\n                BLOCK_SIZE_M=256,\n                BLOCK_SIZE_N=64,'),
    ('launch tile width', 'BLOCK_SIZE_N=64,\n                num_warps=4', 'BLOCK_SIZE_N=128,\n                num_warps=4'),
    ('launch row count', 'output,\n                M_per_split,\n                N,\n                begin_idx,\n                num_splits,\n                BLOCK_SIZE_M=256,\n                BLOCK_SIZE_N=64,',
     'output,\n                total_M,\n                N,\n                begin_idx,\n                num_splits,\n                BLOCK_SIZE_M=256,\n                BLOCK_SIZE_N=64,'),
    ('output-rows assert', 'assert output.shape[0] == M_per_split and', 'assert'),
    ('divisibility assert', ' and total_M % num_splits == 0', ''),
]


def check_mutations(source, model, launch, capped):
    for label, old, new in MUTATIONS:
        if source.count(old) != 1:
            raise ValueError(f'mutation anchor changed: {label}')
        mutant = source.replace(old, new)
        try:
            check_host_calls(mutant, model, launch)
            check_capped_calls(mutant, model[2], capped)
            check_divisibility(mutant)
        except (ValueError, AssertionError):
            continue
        raise ValueError(f'the {label} mutation was not rejected')
    return len(MUTATIONS)


def main():
    original = (HERE/'05-intra-node-reduce-scatter.py').read_text()
    fixed = (HERE/'05-intra-node-reduce-scatter-fixed.py').read_text()
    helper = (HERE/'common_ops_k11.py').read_text()
    lean = (HERE/'Kernels.lean').read_text()
    source_cases = (HERE/'SourceCases.lean.in').read_text()
    if sha256(original.encode()).hexdigest() != '21359c5d1d584aca629763290aa25dc1c1938a3f79cd3a4f30bacfb1564655ad':
        raise ValueError('T05 no longer matches the pinned tutorial')
    if sha256(helper.encode()).hexdigest() != 'b37363354a3774a7e014ad5cc5d8377ec416e98be8faa1bf752fb5b34b0cdea3':
        raise ValueError('K11 no longer matches pinned common_ops.py:145–168')
    before = 'output = torch.empty((M_per_rank, N), dtype=dtype, device=input.device)'
    assert original.count(before) == 1 and fixed == original.replace(before, before.replace('dtype=dtype','dtype=input.dtype'))
    for src, name, sig, abi in [(original,K10,'ringSignature',ABI10), (fixed,K10,'ringSignature',ABI10),
                                 (helper,K11,'barrierSignature',ABI11)]:
        result = check(src, source_cases, name, name, sig, abi)
        if result['status'] != 'PASS' or result['mode'] != 'pasted_body':
            raise ValueError(result)
    probe = subprocess.run(['lake', 'env', 'lean', '--stdin'], input=source_cases, text=True,
                           capture_output=True, cwd=HERE.parents[3], check=False)
    errors = [
        match.group(1) for line in (probe.stdout + probe.stderr).splitlines()
        if (match := re.search(r"\berror(?:\([^)]*\))?: (.*)", line))
    ]
    if probe.returncode != 1 or errors != ['tl.make_block_ptr shape: each entry must be a numeric literal or `$(t)` antiquote',
                                            'unsupported compound statement in Triton body']:
        raise ValueError(f'unexpected full-source results: {probe.returncode}, {errors}')
    check_compiled_sources(lean, function(original,K10), function(helper,K11))
    try:
        run_host(original, object())
    except NameError as exc:
        if exc.name != 'dtype':
            raise
    else:
        raise ValueError('original host unexpectedly returned without a script-level dtype')
    run_host(fixed, object())
    model = lean_host_model()
    launch = lean_launch(lean, (HERE/'Proofs/SourceSegment.lean').read_text())
    check_host_calls(fixed, model, launch)
    capped = lean_launch(lean, (HERE/'Proofs/CappedGridRun.lean').read_text())
    check_capped_calls(fixed, model[2], capped)
    check_divisibility(fixed)
    mutants = check_mutations(fixed, model, launch, capped)
    threads = check_k11_roster(helper)
    print(f'T05 passed: three complete body/ABI checks, both compiled specializations, '
          f'original/fixed host controls, host copies and K10 launch against hostCopySeg/Whole.tiles/ringAt '
          f'({len(HOSTS)} copy shapes, {len(HOSTS + GRIDS)} grid shapes, all ranks), default and capped warps, {len(CAPPED)} capped grids, the T05:135 asserts, '
          f'{mutants}/{mutants} host mutations rejected, and the K11 AOT/source roster ({threads} threads).')


if __name__ == '__main__':
    main()
